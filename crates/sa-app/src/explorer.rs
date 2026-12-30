//! SA's own **Open file** explorer (6.1.1.3 / 6.1.1.5; help items 146/147 and 150/151): one
//! `File ▸ Open file...` for WAV files and for any file read as data.
//!
//! * Directory navigation (Back, Up, Update, editable path), a file list with Name / Type /
//!   Size / Date, fast search in the file name and a `Signals` / `All files` filter. The last
//!   directory is remembered between sessions.
//! * U-40 (GitHub #48): a click on a column header sorts the list by that column (again:
//!   the other direction; ▲ / ▼ on the active one). Date and Size start newest / largest
//!   first, Name and Type A → Z; folders stay above files; the order is remembered in
//!   `settings.json`. The `This PC` level keeps the volumes in the system's order.
//! * U-37 (GitHub #41): a `Drives ▾` menu next to ⬅ ⬆ with the volumes of the computer
//!   (drive letters; `/` and `/Volumes/…`; `/` and `/media/$USER/…`, `/run/media/$USER/…`,
//!   `/mnt/…`) and the home folder; ⬆ at a root goes to the `This PC` level, which lists the
//!   same volumes (double-click or Enter opens one; ⬆ is disabled there). The volumes are
//!   read by background jobs ([`volumes`]).
//! * "Express data of file" box: the header info (`Wave tag`, `Channels`, `Freq rate`,
//!   `Bits per sample`, `Data size`) in white for SA's standard records (PCM 16-bit mono) and
//!   yellow for everything else; for data files the guessed format and where it came from.
//! * Preview of the whole file (SA "Auto preview" / "Hot track"): the amplitude envelope and a
//!   quick sonogram with an automatic level, for the selected file and — with Auto preview
//!   on — for the file under the pointer. Computed by a cancellable background job; moving
//!   to another file cancels the previous one; large files are read in a bounded number of
//!   strided chunks (`sa_io::read_strided`), so a multi-gigabyte record previews in a
//!   fraction of a second.
//! * `Use options` (off by default): Bits, byte order (A = little, B = big), Channels and the
//!   channel (`All - I/Q`, `Ch - N`), Data start, Freq rate and the pre-scaler. Every change
//!   updates the preview, so the right format / rate of an unknown record can be found by
//!   looking at the sonogram. With Use options on, Ok opens the file as data with these
//!   options; off, by its header (WAV) or the data format of a raw extension, a Save As
//!   sidecar or a file name with the sample type and the rate.
//! * F-12: any other file is "Not a sound file" (info: `Not a sound file`, `Data size = N`;
//!   the preview uses a guess): Ok / double-click do not open it but say "Please set / use
//!   options.", switch Use options on and put the focus on its fields; Ok then opens it with
//!   the options.
//! * `Remove DC offset` (U-1, off by default, not remembered between runs): the opened
//!   document has the exact mean of the record removed (I and Q separately); its open record
//!   says so, so Reopen and sessions read the file the same way.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui::{self, Color32, RichText, Sense, Vec2};
use sa_analysis::preview::{self, FilePreview, PreviewParams};

use sa_io::{
    ChannelPick, DataOptions, Endianness, FileProbe, MAX_CHANNELS, RawFormat, ReadPlan, SampleType,
};
use sa_jobs::{Cancelled, JobContext, JobHandle, JobOutcome};

pub mod volumes;
use volumes::Volume;

/// Name of the level above the roots (U-37): the explorer's folder is then an empty path.
pub const THIS_PC: &str = "This PC";

/// How long the pointer rests on a file before Hot track previews it.
const HOVER_DWELL: Duration = Duration::from_millis(120);
/// Finished previews kept for going back and forth.
const CACHE: usize = 24;
/// SA's explorer colours: blue background, yellow graph, white / yellow info text.
// Modern look: list and info box follow the app theme; the preview graph is a dark
// "scope" panel (envelope in cyan, RMS lighter, full scale in red).
const GRAPH_BG: Color32 = Color32::from_rgb(22, 24, 30);
const GRAPH: Color32 = Color32::from_rgb(64, 190, 255);
const GRAPH_RMS: Color32 = Color32::from_rgb(170, 225, 255);
const FULL_SCALE: Color32 = Color32::from_rgb(235, 80, 80);
/// Amber used for non-standard records and messages on the dark graph.
const INFO_WARN: Color32 = Color32::from_rgb(255, 196, 60);
const RADIUS: f32 = 6.0;

/// Amber that stays readable on light and dark panels.
fn warn_color(v: &egui::Visuals) -> Color32 {
    if v.dark_mode {
        INFO_WARN
    } else {
        Color32::from_rgb(176, 112, 0)
    }
}

/// What a preview is computed for: a file, and the data format when Use options is on
/// (`None`: the header / guessed format).
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewKey {
    pub path: PathBuf,
    pub format: Option<RawFormat>,
    /// SigMF: the recording of an archive and the channel to preview (`None`: the first
    /// recording, channel 1).
    pub sigmf: Option<(usize, u16)>,
}

/// A finished preview.
#[derive(Debug)]
pub struct PreviewData {
    pub probe: FileProbe,
    /// Format the preview was read with (`None`: not readable as data, e.g. ADPCM WAV).
    pub format: Option<RawFormat>,
    pub preview: Option<FilePreview>,
    /// The quick sonogram rendered with the automatic level.
    pub image: Option<sa_render::RgbaImage>,
    /// Bytes read from the file.
    pub bytes_read: u64,
    pub elapsed: Duration,
}

/// Outcome of a preview job: the data, or a user-facing error.
pub type PreviewResult = Result<Arc<PreviewData>, String>;

/// Probe `path`, read a bounded strided preview with `format` (else the header / guessed
/// format; a SigMF recording / channel `sigmf`) and build the envelope and quick sonogram.
/// Runs in a job; cancellable between chunks and columns.
pub fn preview_job(
    path: &Path,
    format: Option<RawFormat>,
    sigmf: Option<(usize, u16)>,
    plan: &ReadPlan,
    ctx: &JobContext,
) -> Result<PreviewResult, Cancelled> {
    let t0 = Instant::now();
    let probe = match sigmf {
        Some((r, _)) => FileProbe::probe_sigmf(path, r),
        None => FileProbe::probe(path),
    };
    let probe = match probe {
        Ok(p) => p,
        Err(e) => return Ok(Err(format!("{}: {e}", path.display()))),
    };
    ctx.check()?;
    let fmt = format.or_else(|| match (&probe.kind, sigmf) {
        (sa_io::ProbeKind::Sigmf(rec), Some((_, c))) if c < rec.meta.num_channels => {
            Some(rec.format(c))
        }
        _ => probe.default_format(),
    });
    let mut data = PreviewData {
        probe,
        format: fmt,
        preview: None,
        image: None,
        bytes_read: 0,
        elapsed: Duration::ZERO,
    };
    let cancel = || ctx.is_cancelled();
    // An Aaronia .aid is decoded by its block layout (the default format is only the raw
    // view for Use options); with Use options on it is previewed as the data it is told to be.
    let aid = format.is_none() && matches!(data.probe.kind, sa_io::ProbeKind::Aid(_));
    let source = if aid {
        Some(sa_io::aid::AidFile::open_preview(path).and_then(|a| {
            sa_io::aid::read_strided(&a, plan, &cancel).map(|r| (r, a.sample_rate()))
        }))
    } else {
        // A SigMF pair's samples are in its .sigmf-data.
        fmt.map(|fmt| {
            sa_io::read_strided(data.probe.data_path(), &fmt, plan, &cancel)
                .map(|r| (r, fmt.sample_rate))
        })
    };
    if let Some(source) = source {
        let (read, rate) = match source {
            Ok(r) => r,
            Err(sa_io::Error::Cancelled) => return Err(Cancelled),
            Err(e) => return Ok(Err(format!("{}: {e}", path.display()))),
        };
        ctx.set_progress(0.5);
        data.bytes_read = read.bytes_read;
        let pv = preview::compute(
            &read.chunks,
            read.total_frames,
            read.whole,
            rate,
            &PreviewParams::default(),
            &cancel,
        )
        .map_err(|_| Cancelled)?;
        if pv.cols > 0 {
            data.image = Some(sa_render::render_columns_scaled(
                &pv.sono,
                &pv.peaks,
                pv.bins,
                &sa_render::LevelMap {
                    top_db: pv.top_db,
                    range_db: pv.range_db,
                    alc: false,
                },
                sa_render::Palette::Sa,
                pv.level_k,
            ));
        }
        data.preview = Some(pv);
    }
    data.elapsed = t0.elapsed();
    Ok(Ok(Arc::new(data)))
}

/// The preview job of the explorer: at most one running; asking for another key cancels it.
/// Finished previews are cached by key.
#[derive(Default)]
pub struct PreviewCtl {
    running: Option<(PreviewKey, JobHandle<PreviewResult>)>,
    shown: Option<(PreviewKey, PreviewResult)>,
    cache: Vec<(PreviewKey, Arc<PreviewData>)>,
    /// Jobs started (for tests and the status line).
    pub started: u64,
}

impl std::fmt::Debug for PreviewCtl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreviewCtl")
            .field("running", &self.running.as_ref().map(|(k, _)| k))
            .field("shown", &self.shown.as_ref().map(|(k, _)| k))
            .field("started", &self.started)
            .finish()
    }
}

impl PreviewCtl {
    /// Show the preview of `key`: from the cache, or by starting `job` (cancelling the
    /// running job of another key).
    pub fn want_with<F>(&mut self, key: PreviewKey, job: F)
    where
        F: FnOnce(&JobContext) -> Result<PreviewResult, Cancelled> + Send + 'static,
    {
        if self.running.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        if self.shown.as_ref().is_some_and(|(k, _)| *k == key) {
            // Back to what is shown: the preview of another file is no longer wanted.
            self.cancel();
            return;
        }
        if let Some((_, d)) = self.cache.iter().find(|(k, _)| *k == key) {
            self.shown = Some((key, Ok(Arc::clone(d))));
            // A preview of another file still running is no longer wanted.
            self.cancel();
            return;
        }
        self.cancel();
        self.started += 1;
        let name = key
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.running = Some((key, sa_jobs::spawn(format!("Preview {name}"), job)));
    }

    /// [`PreviewCtl::want_with`] with [`preview_job`].
    pub fn want(&mut self, key: PreviewKey) {
        let (path, fmt, sigmf) = (key.path.clone(), key.format, key.sigmf);
        self.want_with(key, move |ctx| {
            preview_job(&path, fmt, sigmf, &ReadPlan::default(), ctx)
        });
    }

    /// Cancel the running job (its result is dropped).
    pub fn cancel(&mut self) {
        if let Some((_, h)) = self.running.take() {
            h.cancel();
        }
    }

    /// Collect a finished job; `true` if what is shown changed.
    pub fn poll(&mut self) -> bool {
        let Some((_, h)) = &mut self.running else {
            return false;
        };
        let Some(outcome) = h.take_result() else {
            return false;
        };
        let (key, _) = self.running.take().expect("running");
        match outcome {
            JobOutcome::Done(r) => {
                if let Ok(d) = &r {
                    self.cache.retain(|(k, _)| *k != key);
                    self.cache.push((key.clone(), Arc::clone(d)));
                    // Opening with Use options prefilled from the header gives the same
                    // picture: cache it under the explicit format too.
                    if key.format.is_none()
                        && let Some(f) = d.format
                    {
                        let alias = PreviewKey {
                            path: key.path.clone(),
                            sigmf: key.sigmf,
                            format: Some(f),
                        };
                        self.cache.retain(|(k, _)| *k != alias);
                        self.cache.push((alias, Arc::clone(d)));
                    }
                    if self.cache.len() > CACHE {
                        let n = self.cache.len() - CACHE;
                        self.cache.drain(..n);
                    }
                }
                self.shown = Some((key, r));
                true
            }
            JobOutcome::Cancelled => false,
            JobOutcome::Panicked(m) => {
                self.shown = Some((key, Err(format!("preview failed: {m}"))));
                true
            }
        }
    }

    /// `true` while a job runs.
    pub fn busy(&self) -> bool {
        self.running.is_some()
    }

    /// Key and result shown.
    pub fn shown(&self) -> Option<&(PreviewKey, PreviewResult)> {
        self.shown.as_ref()
    }

    /// Key of the running job.
    #[cfg(test)]
    pub fn running_key(&self) -> Option<&PreviewKey> {
        self.running.as_ref().map(|(k, _)| k)
    }

    /// Forget all previews (Update).
    pub fn clear(&mut self) {
        self.cancel();
        self.shown = None;
        self.cache.clear();
    }
}

/// A row of the file list.
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    /// Lower-case name (fast search).
    pub lower: String,
    /// The name folded for the Name order ([`name_sort_key`]: lower case, accents dropped).
    pub sort_key: String,
    pub path: PathBuf,
    pub is_dir: bool,
    pub size: u64,
    pub modified: Option<SystemTime>,
    /// `Folder`, `wav`, `cf32 I/Q`, `data`, or the extension.
    pub kind: String,
    /// A signal file (WAV by header, or a data extension).
    pub signal: bool,
    /// Not a regular file nor a folder (a FIFO, socket or device) or not stat-able: never
    /// opened — no header sniff, no preview, not selectable (`open` of a FIFO without a
    /// writer blocks for ever).
    pub special: bool,
}

/// Type column of a file: WAV by its RIFF header whatever the extension (as SA), SDR data
/// extensions with their sample type, else the extension.
pub fn file_kind(path: &Path) -> (String, bool) {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if sa_io::has_riff_header(path) {
        return ("wav".into(), true);
    }
    if sa_io::sigmf::has_sigmf_extension(path) {
        let k = match ext.as_str() {
            sa_io::sigmf::ARCHIVE_EXT => "SigMF archive",
            sa_io::sigmf::META_EXT => "SigMF meta",
            _ if sa_io::sigmf::is_sigmf(path) => "SigMF data",
            _ => "data .sigmf-data",
        };
        return (k.into(), true);
    }
    if ext == "aid" {
        return ("Aaronia .aid".into(), true);
    }
    if sa_io::has_raw_extension(path) {
        let k = match sa_io::parse_raw_kind(&ext) {
            Some((t, true)) => format!("{t} I/Q"),
            Some((t, false)) => t.to_string(),
            None => format!("data .{ext}"),
        };
        return (k, true);
    }
    // MP3 and other containers are listed with the signals (F-2), opened by their header.
    let audio = matches!(ext.as_str(), "wav" | "mp3" | "wave");
    (ext, audio)
}

/// Type column of an entry that is not opened ([`Entry::special`]).
pub const SPECIAL_KIND: &str = "Special";

/// List `dir`: folders first, then files, by name (case-insensitive); hidden entries skipped.
/// Only regular files are opened (the WAV header sniff): FIFOs, sockets and devices (the
/// test runner's debugger pipes in the temp folder, `/dev`) and entries whose metadata cannot
/// be read are listed as [`SPECIAL_KIND`] without touching them, so the listing always ends.
pub fn list_dir(dir: &Path, cancel: &dyn Fn() -> bool) -> Result<Vec<Entry>, String> {
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut out = Vec::new();
    for e in rd.flatten() {
        if cancel() {
            return Err("cancelled".into());
        }
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = e.path();
        // Follow symlinks (folders' links count as folders).
        let md = std::fs::metadata(&path).ok();
        let is_dir = md.as_ref().is_some_and(|m| m.is_dir());
        let special = !is_dir && !md.as_ref().is_some_and(|m| m.is_file());
        let (kind, signal) = if is_dir {
            ("Folder".to_string(), false)
        } else if special {
            (SPECIAL_KIND.to_string(), false)
        } else {
            file_kind(&path)
        };
        out.push(Entry {
            lower: name.to_lowercase(),
            sort_key: name_sort_key(&name),
            name,
            path,
            is_dir,
            size: md.as_ref().map_or(0, |m| m.len()),
            modified: md.and_then(|m| m.modified().ok()),
            kind,
            signal,
            special,
        });
    }
    out.sort_by(|a, b| compare_entries(a, b, ListSort::default()));
    Ok(out)
}

/// Fast search: entries whose name contains `query` (case-insensitive); with `signals_only`
/// only folders and signal files.
#[cfg(test)]
pub fn filter_entries<'a>(entries: &'a [Entry], query: &str, signals_only: bool) -> Vec<&'a Entry> {
    filter_indices(entries, query, signals_only)
        .into_iter()
        .map(|i| &entries[i])
        .collect()
}

/// Indices of [`filter_entries`].
pub fn filter_indices(entries: &[Entry], query: &str, signals_only: bool) -> Vec<usize> {
    let q = query.trim().to_lowercase();
    entries
        .iter()
        .enumerate()
        .filter(|(_, e)| !signals_only || e.is_dir || e.signal)
        .filter(|(_, e)| q.is_empty() || e.lower.contains(&q))
        .map(|(i, _)| i)
        .collect()
}

/// A column of the file list the rows can be sorted by (U-40, GitHub #48).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum SortKey {
    /// File name, case-insensitive (the default).
    #[default]
    Name,
    /// The Type/Ext column.
    Type,
    /// File size in bytes (folders by name: their size is not shown).
    Size,
    /// Modification time; entries without one go last in both directions.
    Date,
}

impl SortKey {
    /// The four columns in header order with their titles.
    pub const ALL: [(SortKey, &'static str); 4] = [
        (SortKey::Name, "Name"),
        (SortKey::Type, "Type/Ext"),
        (SortKey::Size, "Size"),
        (SortKey::Date, "Date"),
    ];

    /// The direction of the first click on this column: newest / largest first for Date and
    /// Size (what one looks for: the latest record), A → Z for Name and Type.
    pub fn first_descending(self) -> bool {
        matches!(self, SortKey::Size | SortKey::Date)
    }
}

/// The order of the file list (U-40): a column and a direction. Remembered in
/// `settings.json`; the default is Name ascending (SA's order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ListSort {
    pub key: SortKey,
    pub descending: bool,
}

impl ListSort {
    /// The order after a click on the header of `key`: the active column flips its
    /// direction, another column starts in its first direction
    /// ([`SortKey::first_descending`]).
    pub fn clicked(self, key: SortKey) -> ListSort {
        if self.key == key {
            ListSort {
                key,
                descending: !self.descending,
            }
        } else {
            ListSort {
                key,
                descending: key.first_descending(),
            }
        }
    }

    /// The ▲ / ▼ shown after the title of the active column.
    pub fn arrow(self) -> &'static str {
        if self.descending { "▼" } else { "▲" }
    }
}

/// The Name sort key of `name` (U-40): each character of the NFC form decomposed (NFD) with
/// its combining marks dropped, then lower case, so a letter with a diacritic sorts with its
/// base letter (`äpfel` and `Ärger` next to `apple`, `été` among the `e`, `ё` with `е`).
/// Exception: the Cyrillic letters `й` and `ў` are letters of their own (Russian, Ukrainian,
/// Belarusian alphabets), so they are kept (`Индия` < `Иран` < `Йемен`), also when the name
/// is stored decomposed (`и` + U+0306, as macOS file systems may give it: NFC recomposes it
/// first). A few letters without a decomposition fold to their base Latin letters too
/// (`ø` → `o`, `ł` → `l`, `đ` → `d`, `ß` → `ss`, `æ` → `ae`, `œ` → `oe`). Other scripts keep
/// their own letters (no transliteration).
pub fn name_sort_key(name: &str) -> String {
    use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};
    let mut out = String::with_capacity(name.len());
    let mut base = String::new();
    for c in name.nfc() {
        match c {
            'й' | 'Й' => {
                out.push('й');
                continue;
            }
            'ў' | 'Ў' => {
                out.push('ў');
                continue;
            }
            _ => {}
        }
        base.clear();
        base.extend(std::iter::once(c).nfd().filter(|&d| !is_combining_mark(d)));
        for l in base.chars().flat_map(char::to_lowercase) {
            match l {
                'ø' => out.push('o'),
                'ł' => out.push('l'),
                'đ' | 'ð' => out.push('d'),
                'ß' => out.push_str("ss"),
                'æ' => out.push_str("ae"),
                'œ' => out.push_str("oe"),
                'ı' => out.push('i'),
                _ => out.push(l),
            }
        }
    }
    out
}

/// Natural order of two folded names (U-40): runs of ASCII digits compare by their numeric
/// value (`file2` < `file10`; leading zeros ignored at this level, any length — no overflow),
/// everything else by code point of the folded text.
fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let run = |s: &[u8], mut k: usize| {
                while k < s.len() && s[k] == b'0' {
                    k += 1;
                }
                let start = k;
                while k < s.len() && s[k].is_ascii_digit() {
                    k += 1;
                }
                (start, k)
            };
            let (sa, ea) = run(a, i);
            let (sb, eb) = run(b, j);
            let o = (ea - sa)
                .cmp(&(eb - sb))
                .then_with(|| a[sa..ea].cmp(&b[sb..eb]));
            if o != Ordering::Equal {
                return o;
            }
            (i, j) = (ea, eb);
        } else {
            // Byte order of UTF-8 is code point order; the digit runs start on char
            // boundaries (ASCII), so comparing bytes outside them is safe.
            if a[i] != b[j] {
                return a[i].cmp(&b[j]);
            }
            i += 1;
            j += 1;
        }
    }
    (a.len() - i).cmp(&(b.len() - j))
}

/// Name order (U-40): natural order of the folded keys ([`name_sort_key`],
/// [`natural_cmp`]), then the folded keys by code point (`a01` / `a1`), then the original
/// names by code point (`A` before `a`, `e` before `é`), so the order is total.
pub fn compare_names(ka: &str, a: &str, kb: &str, b: &str) -> std::cmp::Ordering {
    natural_cmp(ka, kb)
        .then_with(|| ka.cmp(kb))
        .then_with(|| a.cmp(b))
}

/// Smallest size of the Open file window (points): the list column with its four columns,
/// the side panel and the preview stay usable.
const MIN_WIN_W: f32 = 720.0;
const MIN_WIN_H: f32 = 480.0;

/// Order of two rows under `sort` (U-40): folders always above files; within each group by
/// the column in the chosen direction, ties by name (A → Z, whatever the direction, so the
/// order is total and stable). Entries without a modified time go last when sorted by Date,
/// in both directions; folders are sorted by name under Size (their size is not shown).
pub fn compare_entries(a: &Entry, b: &Entry, sort: ListSort) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let by_name = |a: &Entry, b: &Entry| compare_names(&a.sort_key, &a.name, &b.sort_key, &b.name);
    let dir = |o: Ordering| if sort.descending { o.reverse() } else { o };
    b.is_dir.cmp(&a.is_dir).then_with(|| match sort.key {
        SortKey::Name => dir(by_name(a, b)),
        SortKey::Type => {
            // Case-insensitive without allocating (this runs O(n log n) times).
            let (ka, kb) = (
                a.kind.chars().flat_map(char::to_lowercase),
                b.kind.chars().flat_map(char::to_lowercase),
            );
            dir(ka.cmp(kb)).then_with(|| by_name(a, b))
        }
        SortKey::Size if a.is_dir => by_name(a, b),
        SortKey::Size => dir(a.size.cmp(&b.size)).then_with(|| by_name(a, b)),
        SortKey::Date => match (a.modified, b.modified) {
            (Some(x), Some(y)) => dir(x.cmp(&y)),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        }
        .then_with(|| by_name(a, b)),
    })
}

/// Sort row indices into `entries` (the filtered rows) by [`compare_entries`]; the entries
/// themselves are not touched nor re-read.
pub fn sort_indices(entries: &[Entry], idx: &mut [usize], sort: ListSort) {
    idx.sort_by(|&i, &j| compare_entries(&entries[i], &entries[j], sort));
}

/// A keyboard move in the file list (U-40 follow-up: Home / End / PageUp / PageDown next to
/// the arrows of U-37).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListNav {
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
}

impl ListNav {
    /// The index this key selects among `len` selectable rows from `cur` (none selected: the
    /// first row for Up / Down / Home / PageDown / PageUp, the last for End), `page` rows a
    /// page; clamped at the ends. `None`: no row, or an arrow at the end of the list.
    pub fn target(self, cur: Option<usize>, len: usize, page: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let last = len - 1;
        match (self, cur) {
            (ListNav::Home, _) => Some(0),
            (ListNav::End, _) => Some(last),
            (_, None) => Some(0),
            (ListNav::Up, Some(i)) => i.checked_sub(1),
            (ListNav::Down, Some(i)) => (i < last).then_some(i + 1),
            (ListNav::PageUp, Some(i)) => Some(i.saturating_sub(page.max(1))),
            (ListNav::PageDown, Some(i)) => Some(i.saturating_add(page.max(1)).min(last)),
        }
    }
}

/// The text of a folder in the path field and on the status line: `This PC` for the empty
/// path of that level (U-37).
pub fn dir_text(dir: &Path) -> String {
    if dir.as_os_str().is_empty() {
        THIS_PC.to_string()
    } else {
        dir.display().to_string()
    }
}

/// A path typed in the path field, made absolute (`.`, `..` and relative paths resolved
/// against the current directory), so ⬆ goes to its real parent and not to `This PC`
/// (`Path::new(".").parent()` is the empty path).
pub fn typed_path(t: &str) -> PathBuf {
    let p = PathBuf::from(t);
    if t.is_empty() {
        return p;
    }
    let a = std::path::absolute(&p).unwrap_or(p);
    // POSIX `absolute` keeps `..`; resolve them through the file system (Windows' already
    // did, and its canonical form would be a `\\?\` path).
    if cfg!(not(windows)) && a.components().any(|c| c == std::path::Component::ParentDir) {
        std::fs::canonicalize(&a).unwrap_or(a)
    } else {
        a
    }
}

/// The rows of the `This PC` level (U-37): one folder row per volume, in their order.
pub fn volume_entries(v: &[Volume]) -> Vec<Entry> {
    v.iter()
        .map(|x| Entry {
            lower: x.name.to_lowercase(),
            sort_key: name_sort_key(&x.name),
            name: x.name.clone(),
            path: x.path.clone(),
            is_dir: true,
            size: 0,
            modified: None,
            kind: x.kind.label().to_string(),
            signal: false,
            special: false,
        })
        .collect()
}

/// The tour / test anchor of a column header (U-40).
fn header_anchor(key: SortKey) -> &'static str {
    match key {
        SortKey::Name => "explorer:sort-name",
        SortKey::Type => "explorer:sort-type",
        SortKey::Size => "explorer:sort-size",
        SortKey::Date => "explorer:sort-date",
    }
}

/// File where the last directory is remembered.
fn last_dir_file() -> Option<PathBuf> {
    crate::settings::config_dir().map(|b| b.join("last_dir.txt"))
}

fn load_last_dir() -> Option<PathBuf> {
    let s = std::fs::read_to_string(last_dir_file()?).ok()?;
    let p = PathBuf::from(s.trim_end_matches(['\n', '\r']));
    p.is_dir().then_some(p)
}

fn save_last_dir(dir: &Path) {
    if let Some(f) = last_dir_file() {
        if let Some(parent) = f.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(f, dir.to_string_lossy().as_bytes());
    }
}

/// What the user chose.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::enum_variant_names)] // SA's Open… actions.
pub enum ExplorerAction {
    /// Open by the header (WAV: channel question for stereo) — Use options off.
    OpenHeader(PathBuf),
    /// Open as data with this format (Use options on, or a data file).
    OpenData(PathBuf, RawFormat),
    /// Open a SigMF recording by its metadata: recording of an archive and channel
    /// (0-based), from the SigMF picker under the info box.
    OpenSigmf {
        path: PathBuf,
        recording: usize,
        channel: u16,
    },
    /// Open an Aaronia `.aid` recording by its block headers; `join_parts` reads the
    /// contiguous following part files as one signal (the "Join parts" check box).
    OpenAid { path: PathBuf, join_parts: bool },
    /// An entry or `Clear list` of the `Recent ▾` list (U-31).
    Recent(crate::recent::RecentAction),
}

/// Bits choices (SA: 8 / 16 / 24 / 32 / float; A/B is the byte order).
const BITS: [(SampleType, &str); 9] = [
    (SampleType::U8, "8 (unsigned)"),
    (SampleType::I8, "8 (signed)"),
    (SampleType::I16, "16"),
    (SampleType::U16, "16 (unsigned)"),
    (SampleType::I24, "24"),
    (SampleType::I32, "32"),
    (SampleType::U32, "32 (unsigned)"),
    (SampleType::F32, "float 32"),
    (SampleType::F64, "float 64"),
];

/// SDR presets of the Bits list: type + two channels as I/Q.
const PRESETS: [(&str, SampleType); 4] = [
    ("cf32", SampleType::F32),
    ("cs16", SampleType::I16),
    ("cs8", SampleType::I8),
    ("cu8", SampleType::U8),
];

/// Window id of the explorer (context help, X-1).
pub fn window_id() -> egui::Id {
    egui::Id::unique("sa_open_file")
}

/// The Open file explorer.
pub struct Explorer {
    pub open: bool,
    dir: PathBuf,
    path_text: String,
    back: Vec<PathBuf>,
    entries: Arc<Vec<Entry>>,
    /// Filtered and sorted rows (indices into `entries`) and what they were computed for
    /// (search, filter, listing generation, order).
    filtered: Arc<Vec<usize>>,
    filtered_for: Option<(String, bool, u64, Option<ListSort>)>,
    /// U-40 (GitHub #48): the order of the file list, chosen by a click on a column header
    /// (the app remembers it in `settings.json`).
    pub sort: ListSort,
    list_gen: u64,
    listing: Option<JobHandle<Result<Vec<Entry>, String>>>,
    list_error: Option<String>,
    search: String,
    signals_only: bool,
    selected: Option<PathBuf>,
    /// File under the pointer and since when.
    hover: Option<(PathBuf, Instant)>,
    /// SA "Auto preview" (Hot track): preview the file under the pointer.
    pub auto_preview: bool,
    /// SA "Use options".
    pub use_options: bool,
    /// U-1 "Remove DC offset": open with the exact mean removed (off at start; not saved).
    pub remove_dc: bool,
    /// F-9 "Join parts": an Aaronia `.aid` opens together with the contiguous parts after it
    /// (off at start: one part, files can be 2 GB each; not saved).
    pub join_parts: bool,
    pub opts: DataOptions,
    /// File the options were prefilled for, and whether it was a WAV.
    opts_for: Option<PathBuf>,
    opts_from_wav: bool,
    /// Screenshot mode: the pointer position is unknown, so Hot track is ignored.
    pub ignore_pointer: bool,
    pub preview: PreviewCtl,
    tex: Option<(PreviewKey, egui::TextureHandle)>,
    /// Remember the directory between sessions (off in screenshot mode and tests).
    persist: bool,
    /// The Open Recent list for the `Recent ▾` button (U-31; the app keeps it current).
    pub recent: crate::recent::RecentFiles,
    /// Scroll the list to the selected row once.
    scroll_to_selected: bool,
    /// The rows (indices into the shown rows) painted in the last frame (tests).
    painted_rows: std::ops::Range<usize>,
    /// Height of the side panel's content (last frame): the list row is made at least this
    /// tall while the preview can give way, so the side panel scrolls only in a low window.
    side_content_h: f32,
    /// SigMF picker of the selected file: (recording of an archive, channel), 0-based.
    pub sigmf_pick: (usize, u16),
    /// The last choice came from Segment… (U-7).
    segment_requested: bool,
    /// F-12: "Please set / use options." shown for this file (Ok on a file that is not a
    /// sound file).
    options_message: Option<PathBuf>,
    /// F-12: put the keyboard focus on Data start once.
    focus_options: bool,
    /// U-37: the volumes for the `Drives ▾` menu (read in the background) and their job.
    volumes: Arc<Vec<Volume>>,
    volumes_job: Option<JobHandle<Vec<Volume>>>,
    /// U-37: the highlighted row of the `This PC` level (Enter opens it).
    pc_selected: Option<PathBuf>,
}

impl std::fmt::Debug for Explorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Explorer")
            .field("dir", &self.dir)
            .field("selected", &self.selected)
            .field("use_options", &self.use_options)
            .finish()
    }
}

impl Explorer {
    /// A closed explorer at the remembered directory (else the home / current directory).
    pub fn new(persist: bool) -> Explorer {
        let dir = persist
            .then(load_last_dir)
            .flatten()
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));
        Explorer {
            open: false,
            path_text: dir.display().to_string(),
            dir,
            back: Vec::new(),
            entries: Arc::new(Vec::new()),
            filtered: Arc::new(Vec::new()),
            filtered_for: None,
            sort: ListSort::default(),
            list_gen: 0,
            listing: None,
            list_error: None,
            search: String::new(),
            signals_only: true,
            selected: None,
            hover: None,
            auto_preview: true,
            use_options: false,
            remove_dc: false,
            join_parts: false,
            opts: DataOptions::default(),
            opts_for: None,
            opts_from_wav: false,
            ignore_pointer: false,
            preview: PreviewCtl::default(),
            tex: None,
            persist,
            recent: crate::recent::RecentFiles::default(),
            scroll_to_selected: false,
            painted_rows: 0..0,
            side_content_h: 0.0,
            sigmf_pick: (0, 0),
            segment_requested: false,
            options_message: None,
            focus_options: false,
            volumes: Arc::new(Vec::new()),
            volumes_job: None,
            pc_selected: None,
        }
    }

    /// Open the window at the current directory.
    pub fn show(&mut self) {
        self.open = true;
        self.refresh();
        self.refresh_volumes();
    }

    /// The `This PC` level (U-37) is shown: the folder is the empty path.
    pub fn at_this_pc(&self) -> bool {
        self.dir.as_os_str().is_empty()
    }

    /// The folder shown (empty at the `This PC` level; tests).
    #[cfg(test)]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The volumes of the `Drives ▾` menu (U-37; tests).
    #[cfg(test)]
    pub fn volumes(&self) -> &[Volume] {
        &self.volumes
    }

    /// Re-read the volumes of the `Drives ▾` menu in the background (U-37).
    fn refresh_volumes(&mut self) {
        if self.volumes_job.is_none() {
            self.volumes_job = Some(sa_jobs::spawn("List volumes", |ctx| {
                let v = volumes::list_volumes();
                ctx.check()?;
                Ok(v)
            }));
        }
    }

    /// ⬆ (U-37): the parent folder; from a root the `This PC` level, with that root
    /// highlighted. Nothing at `This PC`.
    fn go_up(&mut self) {
        if self.at_this_pc() {
            return;
        }
        match self.dir.parent() {
            Some(p) => self.go(p.to_path_buf()),
            None => {
                // The volumes are listed in the plain form (`C:\`): a verbatim root
                // (`\\?\C:\`, from a canonical path) is highlighted as that drive.
                self.pc_selected = Some(crate::recent::plain(self.dir.clone()));
                self.go(PathBuf::new());
            }
        }
    }

    /// Open the window with `file` selected (drag-and-drop of a data file, `--show open`),
    /// optionally with Use options on and prefilled with `opts`.
    pub fn show_file(&mut self, file: &Path, opts: Option<RawFormat>) {
        let file = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
        if let Some(d) = file.parent() {
            self.set_dir(d.to_path_buf(), false);
        }
        self.open = true;
        self.refresh();
        self.select(file.clone());
        self.scroll_to_selected = true;
        if let Some(f) = opts
            && let Ok(o) = DataOptions::from_format(&f)
        {
            self.use_options = true;
            self.opts = o;
            self.opts_for = Some(file);
            self.opts_from_wav = false;
        }
    }

    fn set_dir(&mut self, dir: PathBuf, remember: bool) {
        if remember && dir != self.dir {
            self.back.push(self.dir.clone());
        }
        if dir != self.dir {
            // A file of the folder left is no longer the selection (Ok / Enter would open it,
            // the status line would show it).
            self.selected = None;
            self.hover = None;
        }
        self.path_text = dir_text(&dir);
        self.dir = dir;
        self.search.clear();
    }

    fn go(&mut self, dir: PathBuf) {
        self.set_dir(dir, true);
        self.refresh();
    }

    /// Re-read the directory (SA's Update).
    pub fn refresh(&mut self) {
        if self.at_this_pc() {
            self.listing = Some(sa_jobs::spawn("List volumes", |ctx| {
                let v = volumes::list_volumes();
                ctx.check()?;
                Ok(Ok(volume_entries(&v)))
            }));
            return;
        }
        let dir = self.dir.clone();
        self.listing = Some(sa_jobs::spawn("List folder", move |ctx| {
            let cancel = || ctx.is_cancelled();
            let r = list_dir(&dir, &cancel);
            ctx.check()?;
            Ok(r)
        }));
    }

    /// F-12: the message for a file that is not a sound file: "Please set / use options.",
    /// Use options on (prefilled with the preview guess) and the focus on its fields.
    pub fn ask_options(&mut self) {
        let Some(sel) = self.selected.clone() else {
            return;
        };
        self.use_options = true;
        if self.opts_for.as_ref() != Some(&sel) {
            // Options of another file (or none): prefill from this file's preview guess.
            self.opts_for = None;
            self.sync_options();
        }
        self.options_message = Some(sel);
        self.focus_options = true;
    }

    /// The "Please set / use options." message is shown (tests, screenshots).
    pub fn asks_options(&self) -> bool {
        self.options_message.is_some() && self.options_message == self.selected
    }

    fn select(&mut self, path: PathBuf) {
        if self.selected.as_ref() != Some(&path) {
            self.selected = Some(path);
            self.sigmf_pick = (0, 0);
            // SA: the pre-scaler goes back to 1 for another record.
            self.opts.prescale = 1.0;
        }
    }

    /// `true` while the listing or a preview runs (screenshot mode waits for it).
    pub fn busy(&self) -> bool {
        self.open && (self.listing.is_some() || self.volumes_job.is_some() || self.preview.busy())
    }

    /// The preview key the explorer wants now: the hovered file (Auto preview, after a short
    /// dwell), else the selected one with the options when Use options is on.
    fn wanted(&self) -> Option<PreviewKey> {
        if self.auto_preview
            && !self.ignore_pointer
            && let Some((p, t)) = &self.hover
            && t.elapsed() >= HOVER_DWELL
            && Some(p) != self.selected.as_ref()
        {
            return Some(PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: None,
            });
        }
        let path = self.selected.clone()?;
        let format = (self.use_options && self.opts_for.as_ref() == Some(&path))
            .then(|| self.opts.to_format());
        // The SigMF picker (recording / channel) when it is not the default.
        let sigmf = (format.is_none() && self.sigmf_pick != (0, 0)).then_some(self.sigmf_pick);
        Some(PreviewKey {
            path,
            format,
            sigmf,
        })
    }

    /// Part files found next to the selected `.aid` (two or more), from its preview.
    fn aid_part_count(&self) -> Option<usize> {
        let sel = self.selected.as_ref()?;
        let Some((k, Ok(d))) = self.preview.shown() else {
            return None;
        };
        if &k.path != sel {
            return None;
        }
        match &d.probe.kind {
            sa_io::ProbeKind::Aid(i) => i.parts.as_ref().map(|p| p.files.len()).filter(|n| *n > 1),
            _ => None,
        }
    }

    /// Prefill the options for the selected file from its preview (header / guess), or keep
    /// them for a file of the same data type (same extension, no header).
    fn sync_options(&mut self) {
        let Some(sel) = self.selected.clone() else {
            return;
        };
        if self.opts_for.as_ref() == Some(&sel) {
            return;
        }
        let Some((k, Ok(d))) = self.preview.shown() else {
            return;
        };
        if k.path != sel {
            return;
        }
        let same_kind = self.keeps_options(&sel, d.probe.opens_by_header());
        // A layout Use options cannot describe (more than 8 I/Q channels) keeps the options;
        // such a SigMF recording opens by its channel picker.
        if !same_kind
            && let Some(f) = d.format
            && let Ok(o) = DataOptions::from_format(&f)
        {
            self.opts = o;
        }
        self.opts_from_wav = d.probe.opens_by_header();
        self.opts.prescale = 1.0;
        self.opts_for = Some(sel);
    }

    /// Another data file of the same type keeps the current Use options (a folder of unknown
    /// records is usually one format); anything else is prefilled from its header / guess.
    fn keeps_options(&self, path: &Path, is_wav: bool) -> bool {
        self.use_options
            && !is_wav
            && !self.opts_from_wav
            && self
                .opts_for
                .as_ref()
                .is_some_and(|p| p.extension() == path.extension())
    }

    /// Per-frame bookkeeping: listing and preview jobs.
    fn poll(&mut self) {
        if let Some(h) = &mut self.listing
            && let Some(o) = h.take_result()
        {
            self.listing = None;
            match o {
                JobOutcome::Done(Ok(v)) => {
                    self.entries = Arc::new(v);
                    self.list_gen += 1;
                    self.list_error = None;
                }
                JobOutcome::Done(Err(e)) => {
                    self.entries = Arc::new(Vec::new());
                    self.list_gen += 1;
                    self.list_error = Some(e);
                }
                JobOutcome::Cancelled => {}
                JobOutcome::Panicked(m) => self.list_error = Some(m),
            }
        }
        if let Some(h) = &mut self.volumes_job
            && let Some(o) = h.take_result()
        {
            self.volumes_job = None;
            if let JobOutcome::Done(v) = o {
                self.volumes = Arc::new(v);
            }
        }
        self.preview.poll();
        // The options always show the selected file's format (greyed while Use options is
        // off), so switching them on starts from what the file is.
        self.sync_options();
        if let Some(k) = self.wanted() {
            self.preview.want(k);
        }
    }

    /// Draw the explorer; returns the user's choice when Ok / double-click.
    pub fn ui(&mut self, ctx: &egui::Context) -> Option<ExplorerAction> {
        if !self.open {
            return None;
        }
        self.poll();
        let mut action = None;
        let mut open = true;
        let screen = ctx.content_rect();
        let size = Vec2::new(
            (screen.width() - 40.0).clamp(640.0, 1100.0),
            (screen.height() - 60.0).clamp(480.0, 760.0),
        );
        egui::Window::new("SA Open file")
            .id(window_id())
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            // The list column (four columns, 290 px of fixed ones), the 250 px side panel and
            // the preview stay usable; `body` clamps its sizes for the frames of a resize.
            .min_size(Vec2::new(MIN_WIN_W, MIN_WIN_H))
            .default_size(size)
            .default_pos(screen.center() - size / 2.0)
            .show(ctx, |ui| action = self.body(ui));
        if !open {
            self.close();
        }
        if self.busy() || self.hover.is_some() {
            ctx.request_repaint_after(Duration::from_millis(30));
        }
        if action.is_some() {
            self.close();
        }
        action
    }

    /// Close the window (Ok, Cancel, Escape, the title bar's ×); the folder is remembered.
    fn close(&mut self) {
        if self.open && self.persist && !self.at_this_pc() {
            save_last_dir(&self.dir);
        }
        self.open = false;
        self.preview.cancel();
        self.listing = None;
        self.volumes_job = None;
        self.hover = None;
    }

    /// The choice for Ok on the selected file. A file that is not a sound file (F-12) with
    /// Use options off opens nothing: [`Explorer::ask_options`] instead.
    fn choice(&mut self) -> Option<ExplorerAction> {
        let path = self.selected.clone()?;
        let action = self.choice_for(path)?;
        if action.is_none() {
            self.ask_options();
        }
        action
    }

    /// [`Explorer::choice`] without side effects: `Some(None)` if the file needs Use options.
    fn choice_for(&self, path: PathBuf) -> Option<Option<ExplorerAction>> {
        // What the file is: from its preview, else (Ok / Enter before the preview arrived)
        // a quick header probe. `data`: the file the samples are read from (the .sigmf-data
        // of a SigMF pair whose metadata is selected).
        let (by_header, confirmed, default, data, sigmf, aid) = match self.preview.shown() {
            Some((k, Ok(d))) if k.path == path => (
                d.probe.opens_by_header(),
                d.probe.format_confirmed(),
                d.format,
                d.probe.data_path().to_path_buf(),
                matches!(d.probe.kind, sa_io::ProbeKind::Sigmf(_)),
                matches!(d.probe.kind, sa_io::ProbeKind::Aid(_)),
            ),
            _ => match FileProbe::probe(&path) {
                Ok(p) => (
                    p.opens_by_header(),
                    p.format_confirmed(),
                    p.default_format(),
                    p.data_path().to_path_buf(),
                    matches!(p.kind, sa_io::ProbeKind::Sigmf(_)),
                    matches!(p.kind, sa_io::ProbeKind::Aid(_)),
                ),
                Err(_) => return Some(Some(ExplorerAction::OpenHeader(path))),
            },
        };
        if self.use_options && self.opts_for.as_ref() == Some(&path) {
            return Some(Some(ExplorerAction::OpenData(data, self.opts.to_format())));
        }
        if self.use_options {
            if self.keeps_options(&path, by_header) {
                return Some(Some(ExplorerAction::OpenData(data, self.opts.to_format())));
            }
            // Not for a file that is not a sound file: its guess is not on show in the
            // options yet (F-12).
            if confirmed && let Some(f) = default {
                return Some(Some(ExplorerAction::OpenData(data, f)));
            }
        }
        if aid {
            return Some(Some(ExplorerAction::OpenAid {
                path,
                join_parts: self.join_parts,
            }));
        }
        // F-12: not a sound file — the guess is not opened; ask for the options.
        if !confirmed {
            return Some(None);
        }
        if sigmf {
            let (recording, channel) = self.sigmf_pick;
            return Some(Some(ExplorerAction::OpenSigmf {
                path,
                recording,
                channel,
            }));
        }
        // A data file with a known format (raw extension, sidecar, file name) opens with it.
        Some(match default {
            Some(f) if !by_header => Some(ExplorerAction::OpenData(data, f)),
            _ => Some(ExplorerAction::OpenHeader(path)),
        })
    }

    fn body(&mut self, ui: &mut egui::Ui) -> Option<ExplorerAction> {
        let mut action = None;
        // Navigation row.
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.back.is_empty(), egui::Button::new("⬅"))
                .on_hover_text("Back")
                .clicked()
                && let Some(d) = self.back.pop()
            {
                self.set_dir(d, false);
                self.refresh();
            }
            let r = ui
                .add_enabled(!self.at_this_pc(), egui::Button::new("⬆"))
                .on_hover_text("Up one folder; from a drive's root: This PC (the drives)");
            crate::tour::anchor(ui, "explorer:up", r.rect);
            if r.clicked() {
                self.go_up();
            }
            // The volumes (U-37, GitHub #41).
            let vols = Arc::clone(&self.volumes);
            let reading = self.volumes_job.is_some();
            let mut to = None;
            let r = ui.menu_button("Drives ▾", |ui| {
                if vols.is_empty() {
                    ui.weak(if reading {
                        "Reading…"
                    } else {
                        "No drives found"
                    });
                }
                for v in vols.iter() {
                    let icon = match v.kind {
                        volumes::VolumeKind::Home => "🏠",
                        _ => "💽",
                    };
                    if ui
                        .button(format!("{icon} {}", v.name))
                        .on_hover_text(v.path.display().to_string())
                        .clicked()
                    {
                        to = Some(v.path.clone());
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button(format!("💻 {THIS_PC}")).clicked() {
                    to = Some(PathBuf::new());
                    ui.close();
                }
            });
            crate::tour::anchor(ui, "explorer:drives", r.response.rect);
            if r.response.clicked() {
                // Opened: read them again (a pen drive plugged in meanwhile).
                self.refresh_volumes();
            }
            r.response.on_hover_text(
                "The drives / volumes of the computer and the home folder; This PC lists them",
            );
            if let Some(d) = to {
                self.go(d);
            }
            if ui
                .button("⟳")
                .on_hover_text("Update: re-read the folder and the previews")
                .clicked()
            {
                self.preview.clear();
                self.tex = None;
                self.refresh();
            }
            // The Open Recent list of the File menu (U-31).
            let recent = &self.recent;
            let r = ui.menu_button("Recent ▾", |ui| recent.menu_items(ui));
            if let Some(Some(a)) = r.inner {
                action = Some(ExplorerAction::Recent(a));
            }
            crate::tour::anchor(ui, "explorer:recent", r.response.rect);
            r.response
                .on_hover_text("The last files and sessions opened (File ▸ Open Recent)");
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.path_text).desired_width(ui.available_width()),
            );
            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                // This Enter is the path field's: the file list must not see it (it would
                // open the selection).
                ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
                let p = typed_path(self.path_text.trim());
                if self.path_text.trim().eq_ignore_ascii_case(THIS_PC) {
                    self.go(PathBuf::new());
                } else if p.is_dir() {
                    self.go(p);
                } else if p.is_file() {
                    self.show_file(&p, None);
                } else {
                    self.path_text = dir_text(&self.dir);
                }
            }
        });
        ui.separator();
        let total_h = ui.available_height();
        // The preview takes 30 % (150…300 px): at the default size the side panel fits above
        // it without scrolling, and a taller window gives the list most of the extra height.
        let mut graph_h = (total_h * 0.30).clamp(150.0, 300.0);
        let mut top_h = (total_h - graph_h - 58.0).max(160.0);
        // The preview gives way (down to 150) before the side panel has to scroll.
        let want = self.side_content_h.min(total_h - 150.0 - 58.0);
        if want > top_h {
            top_h = want;
            graph_h = (total_h - top_h - 58.0).max(150.0);
        }
        let side_w = 250.0;
        ui.horizontal_top(|ui| {
            // Never negative (egui's debug assertion), also in the frames of a resize.
            let list_w =
                (ui.available_width() - side_w - 2.0 * ui.spacing().item_spacing.x).max(0.0);
            ui.allocate_ui(Vec2::new(list_w, top_h), |ui| {
                ui.set_min_height(top_h);
                ui.vertical(|ui| {
                    let list_h = top_h - 30.0;
                    action = self.file_list(ui, list_h).or(action.take());
                    ui.horizontal(|ui| {
                        ui.set_max_width(ui.available_width());
                        ui.label("Search");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.search)
                                .desired_width((ui.available_width() - 130.0).max(60.0))
                                .hint_text("part of the file name"),
                        );
                        egui::ComboBox::from_id_salt("explorer_filter")
                            .width(100.0)
                            .selected_text(if self.signals_only {
                                "wav & data"
                            } else {
                                "All files"
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.signals_only, true, "wav & data");
                                ui.selectable_value(&mut self.signals_only, false, "All files");
                            });
                    });
                });
            });
            ui.allocate_ui(Vec2::new(side_w, top_h), |ui| {
                ui.set_width(side_w);
                // The side panel scrolls when the window is made lower than it, instead of
                // holding the window at its height (the list and preview then shrink).
                let out = egui::ScrollArea::vertical()
                    .id_salt("explorer-side")
                    .max_height(top_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            if let Some(a) = self.side_panel(ui) {
                                action = Some(a);
                            }
                        });
                    });
                self.side_content_h = out.content_size.y;
            });
        });
        ui.separator();
        self.graph(ui, graph_h);
        // Status: format line and full path.
        let (line, path) = self.status_lines();
        ui.label(RichText::new(line).small());
        ui.label(RichText::new(path).small().weak());
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            self.close();
        }
        action
    }

    fn status_lines(&self) -> (String, String) {
        let key = self.preview.shown().map(|(k, _)| k.path.clone());
        let path = self
            .hover_path()
            .or(self.selected.clone())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| dir_text(&self.dir));
        let line = match self.preview.shown() {
            Some((k, Ok(d))) => {
                let mut s = match (&k.format, &d.format) {
                    (Some(f), _) => format!("Use options: {}", describe(f, d.probe.file_len)),
                    _ => d.probe.format_line(),
                };
                if let Some(pv) = &d.preview {
                    s.push_str(&format!(
                        "  |  preview: {} ({} read in {} ms)",
                        if pv.whole { "whole file" } else { "decimated" },
                        bytes_text(d.bytes_read),
                        d.elapsed.as_millis()
                    ));
                } else {
                    s.push_str("  |  no preview: the codec cannot be read as data");
                }
                if let Some(n) = &d.probe.note {
                    s = format!("{n}. {s}");
                }
                s
            }
            Some((_, Err(e))) => e.clone(),
            None if self.preview.busy() => "Preview…".into(),
            None => String::new(),
        };
        let line = if self.preview.busy() && key.is_some() {
            format!("{line}  (updating…)")
        } else {
            line
        };
        (line, path)
    }

    fn hover_path(&self) -> Option<PathBuf> {
        self.hover
            .as_ref()
            .filter(|_| self.auto_preview)
            .map(|(p, _)| p.clone())
    }

    fn file_list(&mut self, ui: &mut egui::Ui, height: f32) -> Option<ExplorerAction> {
        let mut action = None;
        let row_h = 18.0;
        let w = ui.available_width().max(0.0);
        let cols = [(w - 300.0).max(0.0), 90.0, 90.0, 110.0];
        // Header painted in exactly the list width (widgets with spacing would widen the
        // window a little on every frame).
        // U-40: a click on a title sorts by that column (again: the other direction); the
        // `This PC` level keeps the volumes in the system's order, without arrows.
        let (hr, _) = ui.allocate_exact_size(Vec2::new(w, row_h), Sense::hover());
        let at_pc = self.at_this_pc();
        let mut x = hr.left();
        let mut clicked = None;
        for ((key, t), cw) in SortKey::ALL.into_iter().zip(cols) {
            let r = egui::Rect::from_min_size(egui::pos2(x, hr.top()), Vec2::new(cw, row_h));
            let resp = ui.interact(
                r,
                ui.scope_id().with(("explorer-sort", key)),
                Sense::click(),
            );
            crate::tour::anchor(ui, header_anchor(key), r);
            let v = ui.visuals();
            if !at_pc && resp.hovered() {
                ui.painter()
                    .rect_filled(r, 4.0, v.widgets.hovered.weak_bg_fill);
            }
            let text = if !at_pc && self.sort.key == key {
                format!("{t} {}", self.sort.arrow())
            } else {
                t.to_string()
            };
            ui.painter().with_clip_rect(r).text(
                egui::pos2(x + 4.0, hr.center().y),
                egui::Align2::LEFT_CENTER,
                text,
                egui::FontId::proportional(13.0),
                v.strong_text_color(),
            );
            if !at_pc {
                let resp = resp.on_hover_text(match key {
                    SortKey::Name | SortKey::Type => {
                        "Sort by this column (click again: the other direction)"
                    }
                    SortKey::Size | SortKey::Date => {
                        "Sort by this column, largest / newest first (click again: the other \
                         direction)"
                    }
                });
                if resp.clicked() {
                    clicked = Some(key);
                }
            }
            x += cw;
        }
        // The header is handled before the rows are built, so a click re-sorts them in this
        // frame and the scroll to the selection uses the new order.
        if let Some(k) = clicked {
            self.click_header(k);
        }
        self.update_rows();
        let entries = Arc::clone(&self.entries);
        let idx = Arc::clone(&self.filtered);
        let rows: Vec<&Entry> = idx.iter().map(|&i| &entries[i]).collect();
        // Fast search: the first match in the shown order becomes the selection.
        if !self.search.trim().is_empty()
            && !rows.iter().any(|e| Some(&e.path) == self.selected.as_ref())
            && let Some(first) = rows.iter().find(|e| !e.is_dir && !e.special)
        {
            self.select(first.path.clone());
        }
        let mut hovered_now = None;
        let mut enter_dir = None;
        let frame = egui::Frame::new()
            .fill(ui.visuals().extreme_bg_color)
            .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
            .corner_radius(RADIUS)
            .inner_margin(4.0);
        frame.show(ui, |ui| {
            ui.set_min_height(height - row_h - 8.0);
            let mut sa = egui::ScrollArea::vertical()
                .max_height(height - row_h - 8.0)
                .auto_shrink([false, false]);
            if self.scroll_to_selected
                && let Some(i) = rows
                    .iter()
                    .position(|e| Some(&e.path) == self.selected.as_ref())
            {
                // `show_rows` places the rows one row height plus the item spacing apart.
                let stride = row_h + ui.spacing().item_spacing.y;
                sa = sa.vertical_scroll_offset((i as f32 - 3.0).max(0.0) * stride);
                self.scroll_to_selected = false;
            }
            sa.show_rows(ui, row_h, rows.len(), |ui, range| {
                self.painted_rows = range.clone();
                for e in &rows[range] {
                    let sel = if at_pc {
                        Some(&e.path) == self.pc_selected.as_ref()
                    } else {
                        Some(&e.path) == self.selected.as_ref()
                    };
                    let (rect, resp) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), row_h),
                        Sense::click(),
                    );
                    let p = ui.painter_at(rect);
                    let v = ui.visuals();
                    if sel {
                        p.rect_filled(rect, 4.0, v.selection.bg_fill);
                    } else if resp.hovered() {
                        p.rect_filled(rect, 4.0, v.widgets.hovered.weak_bg_fill);
                    }
                    let color = if sel {
                        v.selection.stroke.color
                    } else if e.is_dir || e.signal {
                        v.strong_text_color()
                    } else {
                        v.weak_text_color()
                    };
                    let font = egui::FontId::proportional(13.0);
                    let mut x = rect.left() + 4.0;
                    let icon = if e.is_dir { "📁 " } else { "" };
                    let texts = [
                        format!("{icon}{}", e.name),
                        e.kind.clone(),
                        if e.is_dir {
                            String::new()
                        } else {
                            e.size.to_string()
                        },
                        e.modified.map(date_text).unwrap_or_default(),
                    ];
                    for (k, (t, cw)) in texts.iter().zip(cols).enumerate() {
                        let clip = egui::Rect::from_min_size(
                            egui::pos2(x, rect.top()),
                            Vec2::new(cw - 6.0, row_h),
                        );
                        let align = if k == 2 {
                            egui::Align2::RIGHT_CENTER
                        } else {
                            egui::Align2::LEFT_CENTER
                        };
                        let pos = if k == 2 {
                            egui::pos2(clip.right(), clip.center().y)
                        } else {
                            egui::pos2(clip.left(), clip.center().y)
                        };
                        p.with_clip_rect(clip)
                            .text(pos, align, t, font.clone(), color);
                        x += cw;
                    }
                    if resp.hovered() && !e.is_dir && !e.special {
                        hovered_now = Some(e.path.clone());
                    }
                    if resp.clicked() {
                        if at_pc {
                            self.pc_selected = Some(e.path.clone());
                        } else if e.is_dir || e.special {
                            self.selected = None;
                        } else {
                            self.select(e.path.clone());
                        }
                    }
                    if resp.double_clicked() {
                        if e.is_dir {
                            enter_dir = Some(e.path.clone());
                        } else if !e.special {
                            self.select(e.path.clone());
                            action = self.choice();
                        }
                    }
                    resp.context_menu(|ui| {
                        if ui.button("Update").clicked() {
                            self.preview.clear();
                            self.refresh();
                            ui.close();
                        }
                        ui.checkbox(&mut self.auto_preview, "Auto preview");
                        if ui.button("Cancel").clicked() {
                            ui.close();
                        }
                    });
                }
            });
            if let Some(e) = &self.list_error {
                ui.colored_label(warn_color(ui.visuals()), e);
            } else if self.listing.is_some() && rows.is_empty() {
                ui.weak("Reading the folder…");
            }
        });
        if let Some(d) = enter_dir {
            self.go(d);
        }
        // Hot track: remember when the pointer came to this file.
        match (&hovered_now, &self.hover) {
            (Some(p), Some((q, _))) if p == q => {}
            (Some(p), _) => self.hover = Some((p.clone(), Instant::now())),
            (None, _) => self.hover = None,
        }
        // Keyboard: arrows, Home / End and PageUp / PageDown move the selection, Enter opens.
        let (nav, enter) = ui.input(|i| {
            let k = |key| i.key_pressed(key);
            let nav = if k(egui::Key::ArrowUp) {
                Some(ListNav::Up)
            } else if k(egui::Key::ArrowDown) {
                Some(ListNav::Down)
            } else if k(egui::Key::Home) {
                Some(ListNav::Home)
            } else if k(egui::Key::End) {
                Some(ListNav::End)
            } else if k(egui::Key::PageUp) {
                Some(ListNav::PageUp)
            } else if k(egui::Key::PageDown) {
                Some(ListNav::PageDown)
            } else {
                None
            };
            (nav, k(egui::Key::Enter))
        });
        // A page: the rows the list area shows in full (at least one).
        let page = {
            let spacing = ui.spacing().item_spacing.y;
            let stride = row_h + spacing;
            // n rows take n·row_h + (n−1)·spacing of the list area's height.
            (((height - row_h - 8.0 + spacing) / stride).floor() as usize).max(1)
        };
        if self.at_this_pc() {
            // U-37: the keys move among the volumes, Enter opens the highlighted one.
            if ui.ctx().egui_wants_keyboard_input() {
                return action;
            }
            let cur = rows
                .iter()
                .position(|e| Some(&e.path) == self.pc_selected.as_ref());
            let next = nav.and_then(|n| n.target(cur, rows.len(), page));
            if let Some(n) = next.and_then(|n| rows.get(n)) {
                self.pc_selected = Some(n.path.clone());
            }
            // Not before the volumes are listed (an Enter in the path field that led here).
            if enter
                && self.listing.is_none()
                && let Some(p) = self.pc_selected.clone()
            {
                self.go(p);
            }
            return action;
        }
        if let Some(nav) = nav.filter(|_| !ui.ctx().egui_wants_keyboard_input()) {
            // Only files are selectable; folders are listed above them, so a move by a page
            // over the files is a move by a page over the shown rows.
            let files: Vec<&Entry> = rows
                .iter()
                .copied()
                .filter(|e| !e.is_dir && !e.special)
                .collect();
            let cur = files
                .iter()
                .position(|e| Some(&e.path) == self.selected.as_ref());
            let next = nav.target(cur, files.len(), page);
            if let Some(n) = next.and_then(|n| files.get(n)) {
                self.select(n.path.clone());
                self.scroll_to_selected = true;
            }
        }
        if enter && !ui.ctx().egui_wants_keyboard_input() && self.selected.is_some() {
            action = self.choice();
        }
        action
    }

    /// Recompute the shown rows (filter, then order) when the listing, the search, the filter
    /// or the order changed; the directory is not re-read. The `This PC` level keeps the
    /// volumes in the order the system lists them (U-40 sorts folders' contents only).
    fn update_rows(&mut self) {
        let sort = (!self.at_this_pc()).then_some(self.sort);
        let key = (self.search.clone(), self.signals_only, self.list_gen, sort);
        if self.filtered_for.as_ref() != Some(&key) {
            let mut idx = filter_indices(&self.entries, &self.search, self.signals_only);
            if let Some(s) = sort {
                sort_indices(&self.entries, &mut idx, s);
            }
            self.filtered = Arc::new(idx);
            self.filtered_for = Some(key);
        }
    }

    /// A click on the header of `key` (U-40): sort by it, or flip the direction of the active
    /// column. The selection stays on the same file (rows are matched by path) and is
    /// scrolled into view.
    fn click_header(&mut self, key: SortKey) {
        self.sort = self.sort.clicked(key);
        self.scroll_to_selected = self.selected.is_some();
    }

    /// The shown rows in order (tests).
    #[cfg(test)]
    fn shown_names(&mut self) -> Vec<String> {
        self.update_rows();
        self.filtered
            .iter()
            .map(|&i| self.entries[i].name.clone())
            .collect()
    }

    /// SigMF picker under the info box: the recording of an archive with several and the
    /// channel of a multi-channel recording; Ok opens that one by its metadata (centre
    /// frequency, annotations, session spec kept). Previewed as chosen.
    fn sigmf_picker(&mut self, ui: &mut egui::Ui) {
        let Some((names, channels)) = (match self.preview.shown() {
            Some((k, Ok(d))) if Some(&k.path) == self.selected.as_ref() => match &d.probe.kind {
                sa_io::ProbeKind::Sigmf(r) => Some((r.archive_names.clone(), r.meta.num_channels)),
                _ => None,
            },
            _ => None,
        }) else {
            return;
        };
        if names.len() < 2 && channels < 2 {
            return;
        }
        let (mut rec, mut ch) = self.sigmf_pick;
        ui.add_enabled_ui(!self.use_options, |ui| {
            egui::Grid::new("explorer_sigmf")
                .num_columns(2)
                .spacing([6.0, 4.0])
                .show(ui, |ui| {
                    if names.len() > 1 {
                        ui.label("Recording");
                        egui::ComboBox::from_id_salt("explorer_sigmf_recording")
                            .width(150.0)
                            .selected_text(names.get(rec).map_or("?", String::as_str))
                            .show_ui(ui, |ui| {
                                for (i, n) in names.iter().enumerate() {
                                    ui.selectable_value(&mut rec, i, n);
                                }
                            })
                            .response
                            .on_hover_text("Recording of the SigMF archive to open");
                        ui.end_row();
                    }
                    if channels > 1 {
                        ui.label("Channel");
                        egui::ComboBox::from_id_salt("explorer_sigmf_channel")
                            .width(80.0)
                            .selected_text(format!("{} of {channels}", ch + 1))
                            .show_ui(ui, |ui| {
                                for c in 0..channels {
                                    ui.selectable_value(&mut ch, c, (c + 1).to_string());
                                }
                            })
                            .response
                            .on_hover_text("Channel of the SigMF recording (core:num_channels)");
                        ui.end_row();
                    }
                });
        });
        if rec != self.sigmf_pick.0 {
            ch = 0;
        }
        self.sigmf_pick = (rec, ch);
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) -> Option<ExplorerAction> {
        let mut action = None;
        // Express data of the file.
        let (lines, standard) = match self.preview.shown() {
            Some((_, Ok(d))) => (d.probe.express_lines(), d.probe.is_standard()),
            Some((_, Err(e))) => (vec![e.clone()], false),
            None => (Vec::new(), true),
        };
        let warn = warn_color(ui.visuals());
        let text = ui.visuals().text_color();
        egui::Frame::new()
            .fill(ui.visuals().faint_bg_color)
            .stroke(egui::Stroke::new(
                1.0,
                if standard {
                    ui.visuals().widgets.noninteractive.bg_stroke.color
                } else {
                    warn
                },
            ))
            .corner_radius(RADIUS)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.set_min_size(Vec2::new(ui.available_width(), 104.0));
                ui.vertical_centered(|ui| {
                    for l in &lines {
                        ui.label(RichText::new(l).color(if standard { text } else { warn }));
                    }
                });
            });
        ui.add_space(4.0);
        self.sigmf_picker(ui);
        let can = self.selected.is_some();
        if self.asks_options() {
            // F-12: SA's "Please set/use options." for a file that is not a sound file.
            egui::Frame::new()
                .stroke(egui::Stroke::new(1.0, warn))
                .corner_radius(RADIUS)
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("Please set / use options.")
                            .strong()
                            .color(warn),
                    )
                    .on_hover_text(
                        "This is not a sound file: its format is unknown. Set Data start, \
                             Channels, Bits and Freq rate (check them on the preview), then Ok",
                    );
                });
            ui.add_space(2.0);
        }
        let r = ui.add_enabled(
            can,
            egui::Checkbox::new(&mut self.use_options, "Use options"),
        );
        let r = r.on_hover_text(
            "Interpret the selected file with these options (Bits, Channels, Data start, Freq \
             rate, pre-scaler) instead of its header",
        );
        if r.changed() && self.use_options {
            // Prefill from the header / guess of the selected file.
            self.opts_for = None;
            self.sync_options();
        }
        if r.changed() && !self.use_options {
            self.options_message = None;
        }
        let before = self.opts;
        let mut new = self.opts;
        ui.add_enabled_ui(self.use_options && can, |ui| {
            egui::Grid::new("explorer_opts")
                .num_columns(2)
                .spacing([6.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Data start");
                    let mut ds = new.data_start as f64;
                    let (ch, r) = crate::ui_kit::num_field(
                        ui,
                        "explorer_data_start",
                        &mut ds,
                        |v| format!("{v:.0}"),
                        110.0,
                        false,
                    );
                    if std::mem::take(&mut self.focus_options) {
                        // F-12: the options to set start here.
                        r.request_focus();
                    }
                    if ch && ds.is_finite() && ds >= 0.0 {
                        new.data_start = ds.round() as u64;
                        // A new start changes the data: read to the end of the file.
                        new.data_len = None;
                    }
                    ui.end_row();
                    ui.label("Channels");
                    ui.horizontal(|ui| {
                        ui.add(
                            crate::ui_kit::NumDrag::new(&mut new.channels)
                                .range(1..=MAX_CHANNELS)
                                .speed(0.05),
                        )
                        .on_hover_text("Interleaved channels in the file (an I/Q file has 2)");
                        egui::ComboBox::from_id_salt("explorer_channel")
                            .width(80.0)
                            .selected_text(new.pick.label())
                            .show_ui(ui, |ui| {
                                for c in new.channel_choices() {
                                    ui.selectable_value(&mut new.pick, c, c.label());
                                }
                            });
                    });
                    ui.end_row();
                    ui.label("Bits");
                    egui::ComboBox::from_id_salt("explorer_bits")
                        .width(130.0)
                        .selected_text(bits_label(new.sample_type))
                        .show_ui(ui, |ui| {
                            for (t, l) in BITS {
                                ui.selectable_value(&mut new.sample_type, t, l);
                            }
                            ui.separator();
                            for (name, t) in PRESETS {
                                let on = new.sample_type == t
                                    && new.pick == ChannelPick::AllIq
                                    && new.channels == 2;
                                if ui.selectable_label(on, format!("{name} (I/Q)")).clicked() {
                                    new.sample_type = t;
                                    new.channels = 2;
                                    new.pick = ChannelPick::AllIq;
                                }
                            }
                        });
                    ui.end_row();
                    ui.label("Byte order");
                    ui.add_enabled_ui(new.sample_type.bytes() > 1, |ui| {
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut new.endianness, Endianness::Little, "A")
                                .on_hover_text("Little-endian (default)");
                            ui.radio_value(&mut new.endianness, Endianness::Big, "B")
                                .on_hover_text("Big-endian");
                        });
                    });
                    ui.end_row();
                    ui.label("Freq rate");
                    let mut sr = new.sample_rate;
                    let (ch, _) = crate::ui_kit::num_field(
                        ui,
                        "explorer_rate",
                        &mut sr,
                        |v| crate::info_overlay::num(v, 6),
                        110.0,
                        false,
                    );
                    if ch && sr.is_finite() && sr > 0.0 {
                        new.sample_rate = sr;
                    }
                    ui.end_row();
                    ui.label("Pre-scaler");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::Slider::new(&mut new.prescale, 0.01..=1000.0)
                                .logarithmic(true)
                                .show_value(false),
                        );
                        ui.add(
                            crate::ui_kit::NumDrag::new(&mut new.prescale)
                                .range(0.01..=1000.0)
                                .speed(0.01)
                                .max_decimals(3),
                        );
                    });
                    ui.end_row();
                });
        });
        new.fix_pick();
        if new != before {
            self.opts.set_keep_prescale(new);
        }
        ui.checkbox(&mut self.auto_preview, "Auto preview")
            .on_hover_text("Preview the file under the pointer (Hot track)");
        ui.checkbox(&mut self.remove_dc, "Remove DC offset")
            .on_hover_text(
                "Subtract the exact mean of the record after reading (I and Q separately for \
                 I/Q). Only 0 Hz changes: no filter, no transient. Info shows the removed \
                 offset; the file itself is not modified.",
            );
        // F-9: several part files of one Aaronia recording.
        if let Some(n) = self.aid_part_count() {
            ui.checkbox(&mut self.join_parts, "Join parts")
                .on_hover_text(format!(
                    "Aaronia .aid: read this part and the contiguous parts after it ({n} part \
                     files in the folder) as one signal; parts that do not continue without a \
                     gap are never joined. Off: only the selected part opens (files can be \
                     2 GB). Memory does not grow with the number of parts: the files are \
                     memory-mapped, a recording over 300 MB asks for a segment (Segment…) and \
                     only that segment is decoded."
                ));
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(can, egui::Button::new("Ok").min_size(Vec2::new(90.0, 24.0)))
                .clicked()
            {
                action = self.choice();
            }
            if ui
                .add(egui::Button::new("Cancel").min_size(Vec2::new(90.0, 24.0)))
                .clicked()
            {
                self.close();
            }
        });
        if ui
            .add_enabled(can, egui::Button::new("Segment…"))
            .on_hover_text(
                "Open only a segment of the file: choose its start and duration first \
                 (files over 300 MB always ask)",
            )
            .clicked()
        {
            action = self.choice();
            self.segment_requested = action.is_some();
        }
        action
    }

    /// `true` once after Segment… was used for the returned choice (U-7).
    pub fn take_segment_request(&mut self) -> bool {
        std::mem::take(&mut self.segment_requested)
    }

    /// The preview: envelope (yellow on blue, full-scale lines in red) and the quick
    /// sonogram below it.
    fn graph(&mut self, ui: &mut egui::Ui, height: f32) {
        let shown = self.preview.shown().cloned();
        let w = ui.available_width();
        let env_h = (height * 0.42).max(50.0);
        let (env_rect, _) = ui.allocate_exact_size(Vec2::new(w, env_h), Sense::hover());
        let (sono_rect, sono_resp) = ui.allocate_exact_size(
            Vec2::new(w, (height - env_h - 4.0).max(0.0)),
            Sense::hover(),
        );
        let p = ui.painter();
        p.rect_filled(env_rect, RADIUS, GRAPH_BG);
        // Faint zero line on the envelope panel.
        p.line_segment(
            [
                egui::pos2(env_rect.left(), env_rect.center().y),
                egui::pos2(env_rect.right(), env_rect.center().y),
            ],
            egui::Stroke::new(1.0, Color32::from_gray(55)),
        );
        let [r, g, b, _] = sa_render::BACKGROUND;
        p.rect_filled(sono_rect, RADIUS, Color32::from_rgb(r, g, b));
        let Some((key, Ok(d))) = shown else {
            if let Some((_, Err(e))) = self.preview.shown() {
                p.text(
                    env_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    e,
                    egui::FontId::proportional(13.0),
                    INFO_WARN,
                );
            }
            return;
        };
        let Some(pv) = &d.preview else {
            p.text(
                env_rect.center(),
                egui::Align2::CENTER_CENTER,
                "No preview for this codec",
                egui::FontId::proportional(13.0),
                INFO_WARN,
            );
            return;
        };
        let font = egui::FontId::monospace(11.0);
        if pv.cols > 0 {
            // Vertical scale: full scale ±1, or the peak for weak records.
            let range = if pv.peak >= 0.25 {
                pv.peak.max(1.0) * 1.05
            } else {
                (pv.peak * 1.1).max(1e-9)
            };
            let mid = env_rect.center().y;
            let ky = env_rect.height() / 2.0 / range;
            let dx = env_rect.width() / pv.cols as f32;
            for (c, ((&lo, &hi), &rms)) in pv
                .env_min
                .iter()
                .zip(&pv.env_max)
                .zip(&pv.env_rms)
                .enumerate()
            {
                let x = env_rect.left() + (c as f32 + 0.5) * dx;
                let y0 = (mid - hi * ky).max(env_rect.top());
                let y1 = (mid - lo * ky).min(env_rect.bottom());
                p.line_segment(
                    [egui::pos2(x, y0), egui::pos2(x, y1.max(y0 + 1.0))],
                    egui::Stroke::new(dx.max(1.0), GRAPH),
                );
                p.line_segment(
                    [egui::pos2(x, mid - rms * ky), egui::pos2(x, mid + rms * ky)],
                    egui::Stroke::new(dx.max(1.0) * 0.5, GRAPH_RMS),
                );
            }
            if range <= 1.06 {
                for s in [-1.0f32, 1.0] {
                    let y = mid - s * ky;
                    p.line_segment(
                        [
                            egui::pos2(env_rect.left(), y),
                            egui::pos2(env_rect.right(), y),
                        ],
                        egui::Stroke::new(1.0, FULL_SCALE),
                    );
                }
            }
            let peak_db = if pv.peak > 0.0 {
                format!("{:.1} dBFS", 20.0 * pv.peak.log10())
            } else {
                "silence".into()
            };
            p.text(
                env_rect.left_top() + Vec2::new(4.0, 2.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "peak {peak_db}{}",
                    if range > 1.06 || pv.peak < 0.25 {
                        " (scaled to the peak)"
                    } else {
                        ""
                    }
                ),
                font.clone(),
                Color32::WHITE,
            );
            p.text(
                env_rect.right_top() + Vec2::new(-4.0, 2.0),
                egui::Align2::RIGHT_TOP,
                format!("{} s", crate::info_overlay::num(pv.duration_secs(), 4)),
                font.clone(),
                Color32::WHITE,
            );
        }
        // Quick sonogram texture (uploaded once per preview).
        if let Some(img) = &d.image {
            if self.tex.as_ref().is_none_or(|(k, _)| *k != key) {
                let ci =
                    egui::ColorImage::from_rgba_unmultiplied([img.width, img.height], &img.pixels);
                self.tex = Some((
                    key.clone(),
                    ui.ctx()
                        .load_texture("explorer_sono", ci, egui::TextureOptions::LINEAR),
                ));
            }
            if let Some((_, t)) = &self.tex {
                p.image(
                    t.id(),
                    sono_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            let (f0, f1) = (pv.bin_freq(0), pv.bin_freq(pv.bins - 1));
            for (y, f, a) in [
                (sono_rect.top() + 2.0, f1, egui::Align2::LEFT_TOP),
                (sono_rect.bottom() - 2.0, f0, egui::Align2::LEFT_BOTTOM),
            ] {
                p.text(
                    egui::pos2(sono_rect.left() + 4.0, y),
                    a,
                    format!("{} Hz", crate::info_overlay::num(f.round(), 9)),
                    font.clone(),
                    Color32::WHITE,
                );
            }
            p.text(
                sono_rect.right_top() + Vec2::new(-4.0, 2.0),
                egui::Align2::RIGHT_TOP,
                format!("FFT {}  top {:.0} dB", pv.fft_size, pv.top_db),
                font,
                Color32::WHITE,
            );
            if let Some(pos) = sono_resp.hover_pos() {
                let fy = (sono_rect.bottom() - pos.y) / sono_rect.height();
                let f =
                    pv.bin_freq(0) + f64::from(fy) * (pv.bin_freq(pv.bins - 1) - pv.bin_freq(0));
                let t =
                    f64::from((pos.x - sono_rect.left()) / sono_rect.width()) * pv.duration_secs();
                // A read-out, not a tooltip: shown with Help ▸ Show tooltips off too (U-36).
                crate::tooltips::readout_at_pointer(
                    &sono_resp,
                    format!(
                        "{} Hz, {} s",
                        crate::info_overlay::num(f.round(), 9),
                        crate::info_overlay::num(t, 4)
                    ),
                );
            }
        }
    }

    /// Paths of the entries listed (tests).
    #[cfg(test)]
    fn names(&self) -> std::collections::HashSet<String> {
        self.entries.iter().map(|e| e.name.clone()).collect()
    }
}

/// Short format description of `f` for the status line.
fn describe(f: &RawFormat, file_len: u64) -> String {
    format!(
        "{}, {} Hz, {} s",
        f.short_description(),
        crate::info_overlay::num(f.sample_rate, 6),
        crate::info_overlay::num(f.frames_in(file_len) as f64 / f.sample_rate, 4)
    )
}

fn bits_label(t: SampleType) -> &'static str {
    BITS.iter().find(|(b, _)| *b == t).map_or("?", |(_, l)| *l)
}

fn bytes_text(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MB", n as f64 / f64::from(1u32 << 20))
    } else if n >= 1 << 10 {
        format!("{:.0} KB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

/// `YYYY-MM-DD HH:MM` (UTC) of a modification time.
fn date_text(t: SystemTime) -> String {
    let Ok(d) = t.duration_since(SystemTime::UNIX_EPOCH) else {
        return String::new();
    };
    let secs = d.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dd = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{dd:02} {:02}:{:02}",
        rem / 3600,
        rem % 3600 / 60
    )
}

#[cfg(test)]
mod f12_tester_tests;
/// Tester's U-40 follow-up tests: Home / End / PageUp / PageDown, the Name collation.
#[cfg(test)]
mod u40f_tester_tests;
/// Tester's U-40 tests: the list sorted by a column (GitHub #48).
#[cfg(test)]
mod u40t_tester_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use sa_core::SignalKind;
    use sa_io::ProbeKind;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sa-app-explorer-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// U-1: "Remove DC offset" is off in a new explorer, also with a remembered folder.
    /// F-9: an `.aid` opens by its block headers; "Join parts" is passed on, off by default,
    /// and offered only when part files are found.
    #[test]
    fn aid_choice_carries_join_parts() {
        let p = std::path::absolute(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sa-io/tests/data/aaronia_part0000.aid"
        ))
        .unwrap();
        let mut ex = Explorer::new(false);
        ex.selected = Some(p.clone());
        let want = |join_parts| {
            Some(ExplorerAction::OpenAid {
                path: p.clone(),
                join_parts,
            })
        };
        assert_eq!(ex.choice(), want(false));
        ex.join_parts = true;
        assert_eq!(ex.choice(), want(true));
    }

    #[test]
    fn join_parts_is_off_by_default() {
        assert!(!Explorer::new(false).join_parts);
        assert!(!Explorer::new(true).join_parts);
    }

    #[test]
    fn remove_dc_is_off_by_default() {
        assert!(!Explorer::new(false).remove_dc);
        assert!(!Explorer::new(true).remove_dc);
    }

    fn wait<T>(mut f: impl FnMut() -> Option<T>) -> T {
        let t0 = Instant::now();
        loop {
            if let Some(v) = f() {
                return v;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn run(ctl: &mut PreviewCtl, key: PreviewKey) -> Arc<PreviewData> {
        ctl.want(key.clone());
        wait(|| {
            ctl.poll();
            match ctl.shown() {
                Some((k, Ok(d))) if *k == key => Some(Arc::clone(d)),
                Some((k, Err(e))) if *k == key => panic!("{e}"),
                _ => None,
            }
        })
    }

    fn write_cf32_tone(p: &Path, n: usize, f_norm: f64, amp: f32) {
        let mut b = Vec::with_capacity(n * 8);
        for i in 0..n {
            let ph = 2.0 * std::f64::consts::PI * f_norm * i as f64;
            b.extend_from_slice(&(amp * ph.cos() as f32).to_le_bytes());
            b.extend_from_slice(&(amp * ph.sin() as f32).to_le_bytes());
        }
        std::fs::write(p, b).unwrap();
    }

    #[test]
    fn preview_job_on_wav() {
        let d = tmp("wav");
        let p = d.join("tone.wav");
        let s = sa_gen::tone(8000.0, 40_000, 1500.0, 0.5, 0.0);
        sa_io::write_wav_file(&p, &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
        let mut ctl = PreviewCtl::default();
        let data = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: None,
            },
        );
        assert!(data.probe.is_wav());
        let pv = data.preview.as_ref().unwrap();
        assert!(pv.whole);
        assert_eq!(pv.kind, SignalKind::Real);
        assert!((pv.duration_secs() - 5.0).abs() < 1e-9);
        assert!((pv.peak - 0.5).abs() < 0.01);
        let (f, _) = pv.strongest().unwrap();
        assert!((f - 1500.0).abs() <= 16.0, "line at {f}");
        let img = data.image.as_ref().unwrap();
        assert_eq!((img.width, img.height), (pv.cols, pv.bins));
        // The same preview again comes from the cache: no new job.
        let started = ctl.started;
        ctl.want(PreviewKey {
            path: d.join("other.wav"),
            sigmf: None,
            format: None,
        });
        ctl.want(PreviewKey {
            path: p.clone(),
            sigmf: None,
            format: None,
        });
        assert_eq!(ctl.started, started + 1);
        assert!(
            !ctl.busy(),
            "the running job of the other file was cancelled"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn preview_job_on_raw_and_options_change_it() {
        let d = tmp("raw");
        let p = d.join("rec_96000SPS.cf32");
        // A tone at +SR/8.
        write_cf32_tone(&p, 96_000, 0.125, 0.25);
        let mut ctl = PreviewCtl::default();
        let base = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: None,
            },
        );
        let pv = base.preview.as_ref().unwrap();
        assert_eq!(pv.kind, SignalKind::Complex);
        assert_eq!(pv.sample_rate, 96_000.0);
        let (f, _) = pv.strongest().unwrap();
        assert!((f - 12_000.0).abs() <= 200.0, "line at {f}");
        let fmt = base.format.unwrap();
        // Use options: another Freq rate scales the line and the duration.
        let mut o = DataOptions::from_format(&fmt).unwrap();
        o.sample_rate = 48_000.0;
        let r = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: Some(o.to_format()),
            },
        );
        let pv2 = r.preview.as_ref().unwrap();
        assert!((pv2.duration_secs() - 2.0).abs() < 1e-9);
        assert!((pv2.strongest().unwrap().0 - 6_000.0).abs() <= 100.0);
        // Ch - 1: the I values as a real signal.
        o.pick = ChannelPick::Ch(0);
        let r = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: Some(o.to_format()),
            },
        );
        let pv3 = r.preview.as_ref().unwrap();
        assert_eq!(pv3.kind, SignalKind::Real);
        assert_eq!(pv3.bins, 257);
        // Pre-scaler ×4 lifts the envelope.
        o.prescale = 4.0;
        let r = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: Some(o.to_format()),
            },
        );
        assert!((r.preview.as_ref().unwrap().peak - 1.0).abs() < 0.01);
        // Wrong Bits (i16): different frames and no clean line.
        let r = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: Some(RawFormat {
                    sample_type: SampleType::I16,
                    ..fmt
                }),
            },
        );
        assert_eq!(r.preview.as_ref().unwrap().total_frames, 192_000);
        // The prefilled format is an alias of the header preview: cached.
        let started = ctl.started;
        ctl.want(PreviewKey {
            path: p.clone(),
            sigmf: None,
            format: Some(fmt),
        });
        assert_eq!(ctl.started, started);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn switching_files_cancels_the_running_preview() {
        let mut ctl = PreviewCtl::default();
        let stopped = Arc::new(AtomicBool::new(false));
        let s2 = Arc::clone(&stopped);
        ctl.want_with(
            PreviewKey {
                path: "/a".into(),
                sigmf: None,
                format: None,
            },
            move |ctx| {
                // A slow preview: runs until cancelled.
                while !ctx.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                s2.store(true, Ordering::SeqCst);
                Err(Cancelled)
            },
        );
        assert!(ctl.busy());
        ctl.want_with(
            PreviewKey {
                path: "/b".into(),
                sigmf: None,
                format: None,
            },
            |_| Ok(Err("b".into())),
        );
        wait(|| stopped.load(Ordering::SeqCst).then_some(()));
        assert_eq!(ctl.running_key().map(|k| k.path.clone()), Some("/b".into()));
        wait(|| {
            ctl.poll();
            ctl.shown().map(|(k, _)| k.path.clone())
        });
        assert_eq!(ctl.shown().unwrap().0.path, PathBuf::from("/b"));
        assert_eq!(ctl.started, 2);
    }

    #[test]
    fn large_file_preview_is_bounded_and_fast() {
        let d = tmp("large");
        let p = d.join("big_2000000SPS.cs16");
        let f = std::fs::File::create(&p).unwrap();
        f.set_len(3 << 30).unwrap();
        drop(f);
        let mut ctl = PreviewCtl::default();
        let t0 = Instant::now();
        let data = run(
            &mut ctl,
            PreviewKey {
                path: p.clone(),
                sigmf: None,
                format: None,
            },
        );
        assert!(
            data.bytes_read <= ReadPlan::default().budget_bytes,
            "{}",
            data.bytes_read
        );
        let pv = data.preview.as_ref().unwrap();
        assert!(!pv.whole);
        assert_eq!(pv.total_frames, (3u64 << 30) / 4);
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// U-37 / F-1: a FIFO (the CI runner's debugger pipes live in the temp folder) is listed
    /// without being opened — `open` of a FIFO without a writer never returns, which left the
    /// listing of the temp folder busy for ever. Its row is `Special`, not a signal, and the
    /// arrows / fast search never select it (no preview, no probe on Ok).
    #[cfg(unix)]
    #[test]
    fn fifo_is_listed_without_opening_it() {
        let d = tmp("fifo");
        let fifo = d.join("a_pipe.wav");
        let st = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(st.success(), "mkfifo");
        let s = sa_gen::tone(8000.0, 100, 100.0, 0.5, 0.0);
        let wav = d.join("b.wav");
        sa_io::write_wav_file(&wav, &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let dd = d.clone();
        std::thread::spawn(move || {
            let _ = tx.send(list_dir(&dd, &|| false));
        });
        let v = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("list_dir blocked on the FIFO")
            .unwrap();
        let names: Vec<&str> = v.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["a_pipe.wav", "b.wav"]);
        assert_eq!(v[0].kind, SPECIAL_KIND);
        assert!(v[0].special && !v[0].signal && !v[0].is_dir);
        assert_eq!(v[1].kind, "wav");
        assert!(!v[1].special && v[1].signal);
        let shown: Vec<&str> = filter_entries(&v, "", true)
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(shown, ["b.wav"], "wav & data leaves the FIFO out");
        // The explorer: the listing ends; ArrowDown and the fast search skip the FIFO.
        let mut ex = Explorer::new(false);
        let mut h = crate::ui_kit::harness::Harness::new();
        ex.show();
        ex.go(d.clone());
        let settle = |h: &mut crate::ui_kit::harness::Harness, ex: &mut Explorer| {
            wait(|| {
                h.frame(Vec::new(), &mut |ui| {
                    let _ = ex.ui(ui.ctx());
                });
                (!ex.busy()).then_some(())
            })
        };
        settle(&mut h, &mut ex);
        assert_eq!(ex.entries.len(), 2);
        ex.signals_only = false;
        h.key(egui::Key::ArrowDown, &mut |ui| {
            let _ = ex.ui(ui.ctx());
        });
        settle(&mut h, &mut ex);
        assert_eq!(ex.selected.as_ref(), Some(&wav), "ArrowDown: the WAV");
        ex.selected = None;
        ex.search = "pipe".into();
        settle(&mut h, &mut ex);
        assert_eq!(ex.selected, None, "the search does not select the FIFO");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn listing_kinds_filter_and_search() {
        let d = tmp("list");
        std::fs::create_dir(d.join("Sub")).unwrap();
        let s = sa_gen::tone(8000.0, 100, 100.0, 0.5, 0.0);
        sa_io::write_wav_file(d.join("b.wav"), &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
        // A WAV with another extension is a WAV (content).
        sa_io::write_wav_file(d.join("a.txt"), &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
        std::fs::write(d.join("UNID_48000SPS.cu8"), [0u8; 16]).unwrap();
        std::fs::write(d.join("notes.md"), b"hello").unwrap();
        std::fs::write(d.join(".hidden"), b"x").unwrap();
        let v = list_dir(&d, &|| false).unwrap();
        let names: Vec<&str> = v.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            ["Sub", "a.txt", "b.wav", "notes.md", "UNID_48000SPS.cu8"]
        );
        let kind = |n: &str| v.iter().find(|e| e.name == n).unwrap().kind.clone();
        assert_eq!(kind("Sub"), "Folder");
        assert_eq!(kind("a.txt"), "wav");
        assert_eq!(kind("UNID_48000SPS.cu8"), "u8 I/Q");
        assert_eq!(kind("notes.md"), "md");
        let shown: Vec<&str> = filter_entries(&v, "", true)
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(shown, ["Sub", "a.txt", "b.wav", "UNID_48000SPS.cu8"]);
        let found: Vec<&str> = filter_entries(&v, "uni", false)
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(found, ["UNID_48000SPS.cu8"]);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn explorer_choice_follows_use_options() {
        let d = tmp("choice");
        let wav = d.join("x.wav");
        let s = sa_gen::tone(8000.0, 8000, 100.0, 0.5, 0.0);
        sa_io::write_wav_file(&wav, &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
        let raw = d.join("y_50000SPS.cf32");
        write_cf32_tone(&raw, 5000, 0.1, 0.5);
        let mut ex = Explorer::new(false);
        ex.show_file(&wav, None);
        wait(|| {
            ex.poll();
            (!ex.busy()).then_some(())
        });
        assert!(ex.names().contains("y_50000SPS.cf32"));
        let wav = std::path::absolute(&wav).unwrap();
        assert_eq!(ex.choice(), Some(ExplorerAction::OpenHeader(wav.clone())));
        // Use options: prefilled from the header, Ok opens as data.
        ex.use_options = true;
        ex.opts_for = None;
        ex.sync_options();
        let ExplorerAction::OpenData(_, f) = ex.choice().unwrap() else {
            panic!()
        };
        assert_eq!(f.sample_rate, 8000.0);
        assert_eq!(f.sample_type, SampleType::I16);
        assert!(f.data_start >= 44);
        // A data file without Use options opens with its guessed format.
        ex.use_options = false;
        let raw = std::path::absolute(&raw).unwrap();
        ex.select(raw.clone());
        wait(|| {
            ex.poll();
            (!ex.busy() && ex.preview.shown().is_some_and(|(k, _)| k.path == raw)).then_some(())
        });
        let ExplorerAction::OpenData(p, f) = ex.choice().unwrap() else {
            panic!()
        };
        assert_eq!(p, raw);
        assert_eq!(f.sample_rate, 50_000.0);
        assert!(f.interleaved_iq);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// F-12: Ok / double-click on a file that is not a sound file opens nothing: the message,
    /// Use options on (prefilled with the preview guess), focus on the fields; Ok again opens
    /// it with the options. Also before the preview arrived (quick probe).
    #[test]
    fn ok_on_not_a_sound_file_asks_for_options() {
        let d = tmp("f12");
        let txt = std::path::absolute(d.join("notes.txt")).unwrap();
        std::fs::write(&txt, b"Just some text.\nNo samples here.\n").unwrap();
        let mut ex = Explorer::new(false);
        ex.show_file(&txt, None);
        wait(|| {
            ex.poll();
            (!ex.busy() && ex.preview.shown().is_some_and(|(k, _)| k.path == txt)).then_some(())
        });
        // The info box: SA's "Not sound file" / "Data size = N".
        let Some((_, Ok(pd))) = ex.preview.shown() else {
            panic!()
        };
        let lines = pd.probe.express_lines();
        assert_eq!(lines[0], "Not a sound file");
        assert_eq!(lines[1], "Data size = 33");
        assert!(pd.preview.is_some(), "the guess is previewed");
        assert!(!ex.use_options);
        assert_eq!(ex.choice(), None);
        assert!(ex.use_options && ex.asks_options() && ex.focus_options);
        assert_eq!(ex.opts_for.as_ref(), Some(&txt));
        // The user sets the options; Ok opens with them.
        ex.opts.sample_type = SampleType::U8;
        ex.opts.sample_rate = 11_025.0;
        let Some(ExplorerAction::OpenData(p, f)) = ex.choice() else {
            panic!()
        };
        assert_eq!(p, txt);
        assert_eq!((f.sample_type, f.sample_rate), (SampleType::U8, 11_025.0));
        // Use options off again: asks again. Another file: no message.
        ex.use_options = false;
        ex.options_message = None;
        assert_eq!(ex.choice(), None);
        assert!(ex.asks_options());
        // Before the preview: the quick probe gives the same answer.
        let other = std::path::absolute(d.join("other.log")).unwrap();
        std::fs::write(&other, b"more text").unwrap();
        let mut ex = Explorer::new(false);
        ex.selected = Some(other.clone());
        assert_eq!(ex.choice(), None);
        assert!(ex.use_options && ex.asks_options());
        ex.select(txt.clone());
        assert!(!ex.asks_options(), "the message belongs to the other file");
        // Use options on for another file (a .cs16), Ok on the text file before its preview:
        // the hidden guess is not opened, the explorer asks.
        let cs16 = std::path::absolute(d.join("rec.cs16")).unwrap();
        std::fs::write(&cs16, [0u8; 64]).unwrap();
        let mut ex = Explorer::new(false);
        ex.use_options = true;
        ex.opts_for = Some(cs16);
        ex.selected = Some(other.clone());
        assert_eq!(ex.choice(), None);
        assert!(ex.use_options && ex.asks_options());
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn preview_of(p: &Path) -> Arc<PreviewData> {
        let p = p.to_path_buf();
        match sa_jobs::spawn("t", move |ctx| {
            preview_job(&p, None, None, &ReadPlan::default(), ctx)
        })
        .join()
        {
            Some(JobOutcome::Done(Ok(d))) => d,
            o => panic!("{o:?}"),
        }
    }

    /// Bin-wise maximum over all columns of the quick sonogram.
    fn max_spectrum(pv: &FilePreview) -> Vec<f32> {
        let mut m = vec![f32::NEG_INFINITY; pv.bins];
        for c in 0..pv.cols {
            for (k, v) in pv.sono[c * pv.bins..(c + 1) * pv.bins].iter().enumerate() {
                m[k] = m[k].max(*v);
            }
        }
        m
    }

    #[test]
    fn short_file_preview_is_not_smeared() {
        let d = tmp("short");
        let mut lines = Vec::new();
        for secs in [2usize, 120] {
            let p = d.join(format!("t{secs}.wav"));
            let s = sa_gen::tone(8000.0, secs * 8000, 1000.0, 0.5, 0.0);
            sa_io::write_wav_file(&p, &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
            let data = preview_of(&p);
            let pv = data.preview.as_ref().unwrap();
            assert!(pv.cols >= 1);
            lines.push(pv.strongest().unwrap());
        }
        let bin = 8000.0 / 512.0;
        for (f, _) in &lines {
            assert!((f - 1000.0).abs() <= bin, "line at {f}");
        }
        assert!(
            (lines[0].1 - lines[1].1).abs() <= 1.0,
            "2 s: {} dB, 120 s: {} dB",
            lines[0].1,
            lines[1].1
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn fsk_170_hz_shows_two_lines() {
        let d = tmp("fsk");
        for secs in [10usize, 30] {
            let p = d.join(format!("fsk{secs}.wav"));
            // Phase-continuous FSK, 10 Bd, 1000 / 1170 Hz, pseudo-random bits.
            let sr = 8000.0;
            let mut ph = 0.0f64;
            let mut state = 0x1234_5678u32;
            let v: Vec<f32> = (0..secs * 8000)
                .map(|i| {
                    if i % 800 == 0 {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                    }
                    let f = if state & 1 == 1 { 1170.0 } else { 1000.0 };
                    ph += 2.0 * std::f64::consts::PI * f / sr;
                    (0.5 * ph.sin()) as f32
                })
                .collect();
            let s = sa_core::Samples::Real(v.into());
            sa_io::write_wav_file(&p, &s, sr, sa_io::WavSampleFormat::Pcm16).unwrap();
            let data = preview_of(&p);
            let pv = data.preview.as_ref().unwrap();
            let m = max_spectrum(pv);
            let bin = |f: f64| (f / (sr / pv.fft_size as f64)).round() as usize;
            let (a, b, mid) = (m[bin(1000.0)], m[bin(1170.0)], m[bin(1085.0)]);
            assert!(
                mid < a.min(b) - 10.0,
                "{secs} s: 1000 Hz {a} dB, 1085 Hz {mid} dB, 1170 Hz {b} dB"
            );
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn ok_before_the_preview_uses_a_quick_probe() {
        let d = tmp("okearly");
        let a = std::path::absolute(d.join("a_50000SPS.cf32")).unwrap();
        let b = std::path::absolute(d.join("b_50000SPS.cf32")).unwrap();
        let w = std::path::absolute(d.join("c.wav")).unwrap();
        write_cf32_tone(&a, 1000, 0.1, 0.5);
        write_cf32_tone(&b, 1000, 0.1, 0.5);
        let s = sa_gen::tone(8000.0, 800, 100.0, 0.5, 0.0);
        sa_io::write_wav_file(&w, &s, 8000.0, sa_io::WavSampleFormat::Pcm16).unwrap();
        let mut ex = Explorer::new(false);
        // No preview yet: the data file still opens as data with its guessed format.
        ex.selected = Some(b.clone());
        let Some(ExplorerAction::OpenData(_, f)) = ex.choice() else {
            panic!()
        };
        assert_eq!((f.sample_rate, f.interleaved_iq), (50_000.0, true));
        // Use options set on `a` carry over to `b` (same kind) …
        ex.use_options = true;
        ex.opts = DataOptions::from_format(&f).unwrap();
        ex.opts.sample_rate = 12_345.0;
        ex.opts_for = Some(a.clone());
        let Some(ExplorerAction::OpenData(_, f)) = ex.choice() else {
            panic!()
        };
        assert_eq!(f.sample_rate, 12_345.0);
        // … but not to a WAV, which uses its header.
        ex.selected = Some(w.clone());
        let Some(ExplorerAction::OpenData(_, f)) = ex.choice() else {
            panic!()
        };
        assert_eq!(f.sample_rate, 8000.0);
        assert!(f.data_start >= 44);
        ex.use_options = false;
        assert_eq!(ex.choice(), Some(ExplorerAction::OpenHeader(w)));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// F-11: the SigMF picker previews and opens the chosen channel by its metadata; Use
    /// options open the .sigmf-data (not the metadata) as data.
    #[test]
    fn sigmf_picker_choice_and_preview() {
        let d = tmp("sigmf_pick");
        let meta = d.join("two.sigmf-meta");
        std::fs::write(
            &meta,
            r#"{"global": {"core:datatype": "ci16_le", "core:sample_rate": 8000,
                "core:num_channels": 2, "core:version": "1.0.0"}}"#,
        )
        .unwrap();
        std::fs::write(d.join("two.sigmf-data"), vec![0u8; 8 * 4000]).unwrap();
        let (kind, signal) = file_kind(&meta);
        assert_eq!((kind.as_str(), signal), ("SigMF meta", true));
        let mut ex = Explorer::new(false);
        ex.select(meta.clone());
        ex.sigmf_pick = (0, 1);
        let key = ex.wanted().unwrap();
        assert_eq!(key.sigmf, Some((0, 1)));
        let pv = run(&mut ex.preview, key);
        let ProbeKind::Sigmf(r) = &pv.probe.kind else {
            panic!("not SigMF")
        };
        assert_eq!(r.meta.num_channels, 2);
        assert_eq!(pv.format.unwrap().channel, 1);
        assert_eq!(
            ex.choice(),
            Some(ExplorerAction::OpenSigmf {
                path: meta.clone(),
                recording: 0,
                channel: 1
            })
        );
        ex.use_options = true;
        // Use options prefilled from the previewed channel: I/Q pair 2.
        ex.opts = DataOptions::from_format(&pv.format.unwrap()).unwrap();
        assert_eq!(ex.opts.pick, ChannelPick::IqPair(1));
        ex.opts_for = Some(meta.clone());
        let Some(ExplorerAction::OpenData(p, f)) = ex.choice() else {
            panic!()
        };
        assert_eq!(p, d.join("two.sigmf-data"));
        assert!(f.interleaved_iq);
        assert_eq!((f.channels, f.channel), (2, 1));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// U-37 (GitHub #41): ⬆ at a root goes to `This PC`, which lists the volumes (the root
    /// highlighted); ⬆ is disabled there; Enter / Back / the path field; the `Drives ▾` menu's
    /// volumes are read in the background.
    #[test]
    fn u37_this_pc_level_and_drives() {
        let root = std::env::temp_dir()
            .ancestors()
            .last()
            .unwrap()
            .to_path_buf();
        let mut ex = Explorer::new(false);
        let mut h = crate::ui_kit::harness::Harness::new();
        crate::tour::set_active(&h.ctx, true);
        ex.show();
        ex.go(root.clone());
        let settle = |h: &mut crate::ui_kit::harness::Harness, ex: &mut Explorer| {
            let t0 = Instant::now();
            loop {
                h.frame(Vec::new(), &mut |ui| {
                    let _ = ex.ui(ui.ctx());
                });
                if !ex.busy() {
                    break;
                }
                assert!(t0.elapsed() < Duration::from_secs(20), "listing");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        settle(&mut h, &mut ex);
        assert!(!ex.volumes().is_empty(), "the Drives menu's volumes");
        assert!(ex.volumes().iter().any(|v| v.path == root));
        // ⬆ at the root: This PC.
        let up = crate::tour::find_anchor(&h.ctx, "explorer:up", None).expect("up");
        h.click(up.center(), egui::PointerButton::Primary, &mut |ui| {
            let _ = ex.ui(ui.ctx());
        });
        settle(&mut h, &mut ex);
        assert!(ex.at_this_pc());
        assert_eq!(ex.path_text, THIS_PC);
        assert_eq!(
            ex.pc_selected.as_ref(),
            Some(&root),
            "the root is highlighted"
        );
        let want: Vec<PathBuf> = volumes::list_volumes()
            .into_iter()
            .map(|v| v.path)
            .collect();
        let got: Vec<PathBuf> = ex.entries.iter().map(|e| e.path.clone()).collect();
        assert_eq!(got, want);
        assert!(ex.entries.iter().all(|e| e.is_dir && !e.kind.is_empty()));
        // ⬆ disabled there: a click does nothing.
        h.click(up.center(), egui::PointerButton::Primary, &mut |ui| {
            let _ = ex.ui(ui.ctx());
        });
        ex.go_up();
        assert!(ex.at_this_pc());
        // Enter opens the highlighted volume.
        h.key(egui::Key::Enter, &mut |ui| {
            let _ = ex.ui(ui.ctx());
        });
        settle(&mut h, &mut ex);
        assert_eq!(ex.dir(), root.as_path());
        assert!(!ex.entries.is_empty());
        // Back returns to This PC and lists the volumes again.
        let b = ex.back.pop().unwrap();
        ex.set_dir(b, false);
        ex.refresh();
        settle(&mut h, &mut ex);
        assert!(ex.at_this_pc());
        assert_eq!(ex.entries.len(), want.len());
        // The arrows move the highlight.
        let i = want.iter().position(|p| Some(p) == ex.pc_selected.as_ref());
        if let Some(i) = i.filter(|i| i + 1 < want.len()) {
            h.key(egui::Key::ArrowDown, &mut |ui| {
                let _ = ex.ui(ui.ctx());
            });
            assert_eq!(ex.pc_selected.as_ref(), Some(&want[i + 1]));
        }
        // The path field: a folder leaves This PC, "This PC" comes back.
        ex.go(root.clone());
        assert!(!ex.at_this_pc());
        ex.go(PathBuf::new());
        assert_eq!(ex.path_text, THIS_PC);
        assert_eq!(ex.status_lines().1, THIS_PC, "the status line's path");
        assert_eq!(dir_text(&root), root.display().to_string());
        // The window closes at This PC without trouble (nothing remembered there).
        ex.close();
        assert!(!ex.open && ex.volumes_job.is_none());
    }

    /// Typed paths are absolute: `.` / `..` / a relative folder, then ⬆ goes to the real
    /// parent (not to This PC); a change of folder drops the selected file.
    #[test]
    fn typed_paths_are_absolute_and_a_new_folder_drops_the_selection() {
        let cwd = std::env::current_dir().unwrap();
        let dot = typed_path(".");
        assert!(dot.is_absolute());
        assert_eq!(dot.canonicalize().unwrap(), cwd.canonicalize().unwrap());
        let up = typed_path("..");
        assert!(
            up.is_absolute()
                && !up
                    .components()
                    .any(|c| c == std::path::Component::ParentDir)
        );
        assert_eq!(
            up.canonicalize().unwrap(),
            cwd.parent().unwrap().canonicalize().unwrap()
        );
        assert_eq!(typed_path(""), PathBuf::new());
        let mut ex = Explorer::new(false);
        ex.go(dot.clone());
        ex.go_up();
        assert!(!ex.at_this_pc(), "⬆ from `.` is its parent");
        assert_eq!(
            ex.dir().canonicalize().unwrap(),
            cwd.parent().unwrap().canonicalize().unwrap()
        );
        ex.select(cwd.join("x.wav"));
        ex.go(PathBuf::new());
        assert_eq!(ex.selected, None, "This PC: no file selected");
    }

    /// A row with the given fields (U-40 sort tests).
    fn row(name: &str, is_dir: bool, size: u64, mtime: Option<u64>, kind: &str) -> Entry {
        Entry {
            name: name.into(),
            lower: name.to_lowercase(),
            sort_key: name_sort_key(name),
            path: PathBuf::from("/x").join(name),
            is_dir,
            size,
            modified: mtime.map(|s| SystemTime::UNIX_EPOCH + Duration::from_secs(s)),
            kind: kind.into(),
            signal: !is_dir,
            special: false,
        }
    }

    fn sorted(v: &[Entry], key: SortKey, descending: bool) -> Vec<&str> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        sort_indices(v, &mut idx, ListSort { key, descending });
        idx.iter().map(|&i| v[i].name.as_str()).collect()
    }

    /// U-40 (GitHub #48): every column in both directions; folders above files; entries
    /// without a modified time last in both directions; ties by name A → Z.
    #[test]
    fn u40_sort_by_each_column() {
        let v = vec![
            row("b.wav", false, 300, Some(20), "wav"),
            row("Zeta", true, 4096, Some(50), "Folder"),
            row("a.cf32", false, 100, Some(30), "cf32 I/Q"),
            row("C.wav", false, 300, None, "wav"),
            row("alpha", true, 64, None, "Folder"),
            row("d.cu8", false, 200, Some(30), "u8 I/Q"),
            row("Beta", true, 128, Some(10), "Folder"),
        ];
        use SortKey::*;
        let dirs_asc = ["alpha", "Beta", "Zeta"];
        let cat = |d: &[&'static str], f: &[&'static str]| [d, f].concat();
        assert_eq!(
            sorted(&v, Name, false),
            cat(&dirs_asc, &["a.cf32", "b.wav", "C.wav", "d.cu8"])
        );
        assert_eq!(
            sorted(&v, Name, true),
            cat(
                &["Zeta", "Beta", "alpha"],
                &["d.cu8", "C.wav", "b.wav", "a.cf32"]
            )
        );
        // Type: cf32 I/Q < u8 I/Q < wav; the wav tie by name.
        assert_eq!(
            sorted(&v, Type, false),
            cat(&dirs_asc, &["a.cf32", "d.cu8", "b.wav", "C.wav"])
        );
        assert_eq!(
            sorted(&v, Type, true),
            cat(&dirs_asc, &["b.wav", "C.wav", "d.cu8", "a.cf32"])
        );
        // Size: folders by name (their size is not shown); the 300 tie by name.
        assert_eq!(
            sorted(&v, Size, true),
            cat(&dirs_asc, &["b.wav", "C.wav", "d.cu8", "a.cf32"])
        );
        assert_eq!(
            sorted(&v, Size, false),
            cat(&dirs_asc, &["a.cf32", "d.cu8", "b.wav", "C.wav"])
        );
        // Date: newest first; the tie at 30 by name; no time last in both directions.
        assert_eq!(
            sorted(&v, Date, true),
            cat(
                &["Zeta", "Beta", "alpha"],
                &["a.cf32", "d.cu8", "b.wav", "C.wav"]
            )
        );
        assert_eq!(
            sorted(&v, Date, false),
            cat(
                &["Beta", "Zeta", "alpha"],
                &["b.wav", "a.cf32", "d.cu8", "C.wav"]
            )
        );
        // The listing itself stays folders first, then A → Z.
        assert_eq!(
            ListSort::default(),
            ListSort {
                key: Name,
                descending: false
            }
        );
        assert_eq!(sorted(&[], Date, true), Vec::<&str>::new());
    }

    /// U-40: a click on another column starts descending for Date / Size and ascending for
    /// Name / Type; a click on the active column flips it.
    #[test]
    fn u40_header_click_toggles() {
        use SortKey::*;
        let s = ListSort::default();
        assert_eq!(s.arrow(), "▲");
        let d = s.clicked(Date);
        assert_eq!((d.key, d.descending, d.arrow()), (Date, true, "▼"));
        let d2 = d.clicked(Date);
        assert_eq!((d2.key, d2.descending), (Date, false));
        assert!(d2.clicked(Date).descending);
        let z = d2.clicked(Size);
        assert_eq!((z.key, z.descending), (Size, true));
        let t = z.clicked(Type);
        assert_eq!((t.key, t.descending), (Type, false));
        let n = t.clicked(Name);
        assert_eq!((n.key, n.descending), (Name, false));
        assert_eq!(
            n.clicked(Name),
            ListSort {
                key: Name,
                descending: true
            }
        );
        // Name descending then Date: Date's own first direction, not the previous one.
        assert!(n.clicked(Name).clicked(Date).descending);
    }

    /// U-40 review: a header click scrolls to the selection in the new order in the same
    /// frame (it used the old row index, so the file ended off-screen in a long folder).
    #[test]
    fn u40_header_click_scrolls_to_the_selection_in_the_new_order() {
        let d = tmp("u40scroll");
        let now = SystemTime::now();
        for k in 0..200u64 {
            let p = d.join(format!("f{k:03}.cu8"));
            std::fs::write(&p, [0u8; 16]).unwrap();
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            // f199 newest: Date ▼ is the reverse of the name order.
            f.set_modified(now - Duration::from_secs(1000 - k)).unwrap();
        }
        let mut ex = Explorer::new(false);
        let mut h = crate::ui_kit::harness::Harness::new();
        crate::tour::set_active(&h.ctx, true);
        ex.show();
        ex.go(d.clone());
        let t0 = Instant::now();
        loop {
            h.frame(Vec::new(), &mut |ui| {
                let _ = ex.ui(ui.ctx());
            });
            if !ex.busy() {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "listing");
            std::thread::sleep(Duration::from_millis(5));
        }
        let visible = |ex: &mut Explorer, name: &str| {
            let i = ex.shown_names().iter().position(|n| n == name).unwrap();
            (ex.painted_rows.contains(&i), i, ex.painted_rows.clone())
        };
        ex.select(d.join("f005.cu8"));
        assert!(visible(&mut ex, "f005.cu8").0, "near the top by Name");
        assert!(ex.painted_rows.len() < 150, "the list scrolls");
        for (key, row) in [(SortKey::Date, 194), (SortKey::Date, 5), (SortKey::Size, 5)] {
            let r = crate::tour::find_anchor(&h.ctx, header_anchor(key), None).expect("header");
            h.click(r.center(), egui::PointerButton::Primary, &mut |ui| {
                let _ = ex.ui(ui.ctx());
            });
            let (shown, i, range) = visible(&mut ex, "f005.cu8");
            assert_eq!(i, row, "{key:?}");
            assert!(
                shown,
                "{key:?}: row {i} painted after the click ({range:?})"
            );
            h.frame(Vec::new(), &mut |ui| {
                let _ = ex.ui(ui.ctx());
            });
            let (shown, _, range) = visible(&mut ex, "f005.cu8");
            assert!(shown, "{key:?}: row {i} still painted ({range:?})");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// U-40 on a real folder through the window: clicks on the headers re-sort the rows (the
    /// folder is not re-read), the selection stays on the same file, the arrows follow the
    /// shown order, the search filters the sorted rows, and the `This PC` level is not sorted.
    #[test]
    fn u40_header_clicks_sort_keep_selection_and_filter() {
        let d = tmp("u40");
        std::fs::create_dir(d.join("Sub")).unwrap();
        let now = SystemTime::now();
        // Sizes and times not in name order: c newest / smallest, a oldest / largest.
        for (name, n, age) in [
            ("a.wav", 4000, 300),
            ("b.wav", 2000, 200),
            ("c.wav", 100, 100),
        ] {
            let p = d.join(name);
            sa_io::write_wav_file(
                &p,
                &sa_gen::tone(8000.0, n, 100.0, 0.5, 0.0),
                8000.0,
                sa_io::WavSampleFormat::Pcm16,
            )
            .unwrap();
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(now - Duration::from_secs(age)).unwrap();
        }
        std::fs::write(d.join("x_signal.cu8"), vec![0u8; 50_000]).unwrap();
        let mut ex = Explorer::new(false);
        let mut h = crate::ui_kit::harness::Harness::new();
        crate::tour::set_active(&h.ctx, true);
        ex.show();
        ex.go(d.clone());
        let settle = |h: &mut crate::ui_kit::harness::Harness, ex: &mut Explorer| {
            let t0 = Instant::now();
            loop {
                h.frame(Vec::new(), &mut |ui| {
                    let _ = ex.ui(ui.ctx());
                });
                if !ex.busy() {
                    break;
                }
                assert!(t0.elapsed() < Duration::from_secs(20), "listing");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        settle(&mut h, &mut ex);
        assert_eq!(
            ex.shown_names(),
            ["Sub", "a.wav", "b.wav", "c.wav", "x_signal.cu8"]
        );
        ex.select(d.join("b.wav"));
        let gen0 = ex.list_gen;
        let click = |h: &mut crate::ui_kit::harness::Harness, ex: &mut Explorer, key| {
            let r = crate::tour::find_anchor(&h.ctx, header_anchor(key), None).expect("header");
            h.click(r.center(), egui::PointerButton::Primary, &mut |ui| {
                let _ = ex.ui(ui.ctx());
            });
        };
        // Date: newest first.
        click(&mut h, &mut ex, SortKey::Date);
        assert_eq!(
            ex.sort,
            ListSort {
                key: SortKey::Date,
                descending: true
            }
        );
        let names = ex.shown_names();
        assert_eq!(names[0], "Sub");
        assert_eq!(&names[2..], ["c.wav", "b.wav", "a.wav"]);
        assert_eq!(ex.selected.as_deref(), Some(d.join("b.wav").as_path()));
        // Again: oldest first.
        click(&mut h, &mut ex, SortKey::Date);
        assert!(!ex.sort.descending);
        assert_eq!(&ex.shown_names()[1..4], ["a.wav", "b.wav", "c.wav"]);
        // Size: largest first.
        click(&mut h, &mut ex, SortKey::Size);
        assert_eq!(
            ex.shown_names(),
            ["Sub", "x_signal.cu8", "a.wav", "b.wav", "c.wav"]
        );
        assert_eq!(ex.selected.as_deref(), Some(d.join("b.wav").as_path()));
        // The arrows move in the shown order.
        h.key(egui::Key::ArrowUp, &mut |ui| {
            let _ = ex.ui(ui.ctx());
        });
        assert_eq!(ex.selected.as_deref(), Some(d.join("a.wav").as_path()));
        h.key(egui::Key::ArrowUp, &mut |ui| {
            let _ = ex.ui(ui.ctx());
        });
        assert_eq!(
            ex.selected.as_deref(),
            Some(d.join("x_signal.cu8").as_path())
        );
        // Search + order: the matches in the chosen order, the selection kept when it matches.
        ex.select(d.join("b.wav"));
        ex.search = ".wav".into();
        assert_eq!(ex.shown_names(), ["a.wav", "b.wav", "c.wav"]);
        click(&mut h, &mut ex, SortKey::Size);
        assert!(!ex.sort.descending);
        assert_eq!(ex.shown_names(), ["c.wav", "b.wav", "a.wav"]);
        assert_eq!(ex.selected.as_deref(), Some(d.join("b.wav").as_path()));
        // The Signals filter with the order.
        ex.search.clear();
        std::fs::write(d.join("notes.md"), b"hello").unwrap();
        assert_eq!(
            ex.list_gen, gen0,
            "the header clicks did not re-read the folder"
        );
        ex.refresh();
        settle(&mut h, &mut ex);
        assert!(ex.signals_only);
        assert!(!ex.shown_names().contains(&"notes.md".to_string()));
        ex.signals_only = false;
        assert_eq!(ex.shown_names()[1], "notes.md", "the smallest file first");
        // This PC: the volumes keep the system's order whatever the order chosen.
        ex.sort = ListSort {
            key: SortKey::Name,
            descending: true,
        };
        ex.go(PathBuf::new());
        settle(&mut h, &mut ex);
        let want: Vec<String> = ex.entries.iter().map(|e| e.name.clone()).collect();
        assert_eq!(ex.shown_names(), want);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// U-40 follow-up: the keys' targets (Home / End / pages clamped, arrows stop at the
    /// ends, nothing selected: the first row, End: the last; no rows: nothing).
    #[test]
    fn u40_list_nav_targets() {
        use ListNav::*;
        assert_eq!(Home.target(Some(7), 10, 4), Some(0));
        assert_eq!(End.target(None, 10, 4), Some(9));
        assert_eq!(Home.target(None, 10, 4), Some(0));
        assert_eq!(PageDown.target(None, 10, 4), Some(0));
        assert_eq!(PageDown.target(Some(2), 10, 4), Some(6));
        assert_eq!(PageDown.target(Some(7), 10, 4), Some(9));
        assert_eq!(PageUp.target(Some(6), 10, 4), Some(2));
        assert_eq!(PageUp.target(Some(2), 10, 4), Some(0));
        assert_eq!(
            PageUp.target(Some(5), 10, 0),
            Some(4),
            "a page is at least a row"
        );
        assert_eq!(PageDown.target(Some(5), 10, usize::MAX), Some(9));
        assert_eq!(Up.target(Some(0), 10, 4), None);
        assert_eq!(Down.target(Some(9), 10, 4), None);
        assert_eq!(Down.target(Some(3), 10, 4), Some(4));
        for k in [Up, Down, Home, End, PageUp, PageDown] {
            assert_eq!(k.target(None, 0, 4), None, "{k:?} with no rows");
        }
    }

    /// U-40 follow-up: the Name collation — accents and case folded to the base letter,
    /// natural number order, and ties broken so the order stays total.
    #[test]
    fn u40_name_collation() {
        assert_eq!(name_sort_key("Ärger"), "arger");
        assert_eq!(name_sort_key("ÉTÉ_ñ"), "ete_n");
        assert_eq!(name_sort_key("Ørsted Łódź straße"), "orsted lodz strasse");
        assert_eq!(name_sort_key("Ёлка"), "елка");
        // й / ў are letters of their own, precomposed or decomposed (macOS).
        assert_eq!(name_sort_key("Йемен"), "йемен");
        assert_eq!(name_sort_key("И\u{306}емен"), "йемен");
        assert_eq!(name_sort_key("и\u{306}"), "й");
        assert_eq!(name_sort_key("Ўладзімір"), "ўладзімір");
        assert_eq!(name_sort_key("у\u{306}"), "ў");
        assert_eq!(name_sort_key("Е\u{308}лка"), "елка");
        let cy: Vec<Entry> = [
            "Йемен",
            "Иран",
            "И\u{306}ордания",
            "Индия",
            "Узбекистан",
            "Ўзбекістан",
        ]
        .iter()
        .map(|n| row(n, false, 0, None, "wav"))
        .collect();
        assert_eq!(
            sorted(&cy, SortKey::Name, false),
            [
                "Индия",
                "Иран",
                "Йемен",
                "И\u{306}ордания",
                "Узбекистан",
                "Ўзбекістан"
            ]
        );
        assert_eq!(name_sort_key("日本"), "日本");
        let v: Vec<Entry> = [
            "Zebra.wav",
            "file10.wav",
            "été.wav",
            "file2.wav",
            "äpfel.wav",
            "apple.wav",
            "file02.wav",
            "Apfel.wav",
            "file1.wav",
            "e.wav",
            "日本.wav",
            "file.wav",
        ]
        .iter()
        .map(|n| row(n, false, 0, None, "wav"))
        .collect();
        assert_eq!(
            sorted(&v, SortKey::Name, false),
            [
                "Apfel.wav",
                "äpfel.wav",
                "apple.wav",
                "e.wav",
                "été.wav",
                "file.wav",
                "file1.wav",
                "file02.wav",
                "file2.wav",
                "file10.wav",
                "Zebra.wav",
                "日本.wav"
            ]
        );
        // Long digit runs: no overflow, compared by value.
        let big = "9".repeat(40);
        assert_eq!(
            natural_cmp(&format!("a{big}"), &format!("a1{big}")),
            std::cmp::Ordering::Less
        );
        assert_eq!(natural_cmp("a007b", "a7b"), std::cmp::Ordering::Equal);
        assert_eq!(
            compare_names("a007b", "a007b", "a7b", "a7b"),
            std::cmp::Ordering::Less,
            "folded text breaks the tie"
        );
        assert_eq!(
            compare_names("e", "E", "e", "e"),
            std::cmp::Ordering::Less,
            "then the original name"
        );
    }

    #[test]
    fn dates() {
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        assert_eq!(date_text(t), "2023-11-14 22:13");
    }
}

#[cfg(test)]
mod u37_tester_tests;
