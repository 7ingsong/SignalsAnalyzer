//! Aaronia `.aid` I/Q recordings (RTSA Suite Pro / Spectran), read natively (F-9).
//!
//! **The format is not documented by Aaronia.** The layout below was reverse-engineered from
//! real recordings (three consecutive parts of one RTSA recording) and is labelled as such in
//! every Info panel ("Aaronia .aid (reverse-engineered layout)"). Treat the decoder as a best
//! effort: anything that does not fit the layout is reported (gaps, invalid blocks, stopped
//! decoding), never silently repaired.
//!
//! # Layout (all little-endian)
//!
//! A file is a sequence of 8192-byte blocks = 2048 `i32` words. A trailing partial block is
//! ignored. Every block:
//!
//! | word(s)    | meaning |
//! |------------|---------|
//! | 0          | magic `0xFB746572` |
//! | 1          | 2048 (block size in words) |
//! | 2          | block counter, +1 per block, restarts at 0 in every part file |
//! | 7          | 2022 = number of payload words |
//! | 8          | timer in microseconds (32-bit, quantised to whole µs, wraps every 71.6 min) |
//! | 13         | centre frequency, Hz (**unsigned** 32-bit; 0 = not set) |
//! | 22         | running sample counter, +1011 per block, restarts at 0 in every part file |
//! | 24, 25     | constant pair `0x80000000, 0xFFFF0000`: header extension, not a sample |
//! | 26 ..= 2047 | 2022 words = **1011 complex samples** (I, Q as `i32`, value = `i32 >> 8`, 24 bit signed; the low byte is always 0) |
//!
//! Words 3, 4, 6, 9, 15, 16..=21 are constant in all samples seen and of **unknown meaning**:
//! they are not interpreted (word 16 = 102400000 and word 18 = 256 match one recording only;
//! they are *not* a sample rate or a block count). Words 5, 10..=12, 14, 23 are zero.
//!
//! * **Samples**: 24-bit full scale is ±1.0 (`value / 8388608`), the convention of the 24-bit
//!   WAV / RAW readers ([`crate::SampleType::I24`]); `i32 >> 8` divided by 2^23 equals the
//!   `i32` divided by 2^31 exactly. All 1011 samples of every block are decoded: no sample is
//!   dropped and none invented (an earlier converter read 1010 samples and interpolated a
//!   "seam" sample; the correlation of neighbouring samples across the block boundary, 0.964,
//!   equals the one inside the blocks, 0.962, only with 1011 contiguous samples).
//! * **Sample rate** is *not* in the header. It is derived from the timer (one block =
//!   1011 samples, the true block period is 1011 / rate: 101.1 µs at 10 MHz, but the timer is
//!   quantised to whole µs, so the period is taken over the whole file, `(t_last − t_first) /
//!   (blocks − 1)`, never from single block differences), then snapped to the coarsest of
//!   1 MHz / 100 kHz / 10 kHz / 1 kHz whose relative error is below `max(100 ppm, 2 µs /
//!   span)` ([`snap_rate`]; at most 5 %). A recording that is too short or has an implausible
//!   timer is read at [`FALLBACK_SAMPLE_RATE`], flagged [`RateSource::Assumed`]. The caller
//!   may override the rate ([`AidOptions::sample_rate`], `--raw-sr`).
//! * **Gaps**: the block counter (and the sample counter) is checked from block to block.
//!   A jump of `n` missing blocks up to [`AidOptions::max_gap_blocks`] ([`MAX_GAP_BLOCKS`],
//!   10 000 blocks ≈ 1 s at 10 MHz) is **filled with zero samples** (`n × 1011`) so the time
//!   axis stays right, and recorded as a [`Gap`]. A block with a bad magic / size / payload
//!   word is an invalid block: it is treated as missing (zeros) and the block counter of the
//!   next valid block decides how many blocks are missing. A repeated or backwards counter, a
//!   jump above the limit, or more invalid blocks in a row than the limit **stop decoding at
//!   that position** ([`Stop`]); the rest of the file is ignored and Info says so. Invalid
//!   blocks at the very end of a file are dropped (counted in [`AidInfo::trailing_invalid`]).
//! * **Parts**: RTSA writes long recordings as `<YYYY.MM.DD-HH.MM.SS>-<device>_part<NNNN>_<offset>s.aid`
//!   (date and time local, zone unknown). The first block timer of part N+1 equals the last
//!   block timer of part N plus one block period ([`Link`]). Contiguous parts can be read as
//!   one signal ([`AidFile::open_joined`], [`AidFile::open_parts`]); parts that are not
//!   contiguous are never joined: the gap in µs is reported.
//!
//! **Known limits:** opening scans the header of every block once (headers are parsed in
//! parallel, the counter state machine runs in file order; the Open file explorer and
//! previews use [`probe_info`] / [`AidFile::open_preview`], which read only the first and last
//! block and mark the rate as an estimate); a file the OS truncates while it is mapped can
//! still crash the process (as for every mapped source); at most 10 000 sibling part files
//! are listed; the tolerance for "contiguous" is 2 µs because the timer is whole µs.
//!
//! Files are read through read-only memory maps; offsets are `u64`, so files above 4 GiB
//! work. Opening scans the 28 header bytes of every block once (no sample data is decoded).

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use sa_core::{Complex32, Samples, Signal, SignalInfo};

use crate::error::{Error, Result};
use crate::segment::{Extent, Segment};
use crate::source::SourceBytes;

/// Magic number of word 0 of every block.
pub const MAGIC: u32 = 0xFB74_6572;
/// Bytes per block.
pub const BLOCK_BYTES: usize = 8192;
/// Complex samples per block.
pub const SAMPLES_PER_BLOCK: usize = 1011;
/// Most blocks of a counter jump that are zero-filled (≈ 1 s at 10 MHz, 80 MB of samples);
/// bigger jumps stop decoding. Fixed on purpose (no CLI / app setting): it only bounds how
/// much zero fill a damaged file may produce, and does not touch the processing of the
/// signal. A recording without lost blocks (the normal case) never reaches it, and in a file
/// with a smaller gap the samples are decoded identically whatever the limit.
pub const MAX_GAP_BLOCKS: u64 = 10_000;
/// Most blocks that all gaps of a file together may fill with zeros (≈ 10 s at 10 MHz, 800 MB
/// of samples: the order of the app's decoded-memory budget), and never more than ten times
/// the valid blocks read so far (but at least one gap of [`MAX_GAP_BLOCKS`]): a damaged file
/// with a jump on every block must not become a signal of petabytes.
pub const MAX_TOTAL_FILL_BLOCKS: u64 = 100_000;
/// Sample rate used when the header timer gives none (fewer than two valid blocks, or an
/// implausible timer): 10 MHz, the rate of the recordings the layout was derived from.
pub const FALLBACK_SAMPLE_RATE: f64 = 10e6;
/// Text of the "Recorder" row of the Info panel.
pub const RECORDER: &str = "Aaronia .aid (reverse-engineered layout)";
/// Tolerance of the contiguity check of two parts, µs: timers are quantised to whole µs.
pub const CONTIGUITY_TOLERANCE_US: f64 = 2.0;

/// Bytes of a block header that are read.
const HEADER_BYTES: usize = 128;
/// Most blocks searched backwards from the end of a file for its last valid block.
const EDGE_SEARCH_BLOCKS: u64 = 256;
const W_SIZE: usize = 1;
const W_COUNTER: usize = 2;
const W_PAYLOAD: usize = 7;
const W_TIMER: usize = 8;
const W_CENTRE: usize = 13;
const W_SAMPLE_COUNTER: usize = 22;
const W_FIRST_SAMPLE: usize = 26;
const BLOCK_WORDS: u32 = 2048;
const PAYLOAD_WORDS: u32 = 2022;
/// Scale of a 24-bit value to ±1.0.
const SCALE: f32 = 1.0 / 8_388_608.0;
/// Most sibling part files listed.
const MAX_SIBLINGS: usize = 10_000;
/// Most part files read as one signal ([`AidFile::open_joined`], and the files a joined
/// source's fingerprint covers).
pub const MAX_JOIN_PARTS: usize = 256;
/// Most frames one read decodes (64 GiB of `Complex32`).
const MAX_READ_FRAMES: u64 = (64u64 << 30) / 8;

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

/// `true` if `head` (the first bytes of a file) starts an `.aid` file: magic and block size.
pub fn is_aid_header(head: &[u8]) -> bool {
    head.len() >= 8 && word(head, 0) == MAGIC && word(head, W_SIZE) == BLOCK_WORDS
}

/// `true` if the file at `path` starts with the `.aid` magic (not decided by the extension;
/// unreadable or shorter files give `false`).
pub fn is_aid(path: &Path) -> bool {
    use std::io::Read;
    let mut buf = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok()
        && is_aid_header(&buf)
}

/// The header words of a valid block that matter here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockHdr {
    pub counter: u32,
    pub timer: u32,
    pub centre: u32,
    pub sample_counter: u32,
}

/// Header of the block at the start of `b` (at least [`HEADER_BYTES`] bytes); `None` if it is
/// shorter or magic, size or payload words are wrong.
pub(crate) fn parse_block(b: &[u8]) -> Option<BlockHdr> {
    if b.len() < HEADER_BYTES
        || word(b, 0) != MAGIC
        || word(b, W_SIZE) != BLOCK_WORDS
        || word(b, W_PAYLOAD) != PAYLOAD_WORDS
    {
        return None;
    }
    Some(BlockHdr {
        counter: word(b, W_COUNTER),
        timer: word(b, W_TIMER),
        centre: word(b, W_CENTRE),
        sample_counter: word(b, W_SAMPLE_COUNTER),
    })
}

/// Snap a rate estimated from the header timer to a round value: the coarsest of 1 MHz,
/// 100 kHz, 10 kHz, 1 kHz whose relative error is below `max(100 ppm, 2 µs / span_us)`
/// (never above 5 %), `None` if none is. `span_us` is the time the estimate is based on.
///
/// ```text
/// 9 999 806 Hz over 25 780 µs  ->  10 000 000 Hz  (19 ppm off the 1 MHz grid)
/// 10 240 000 Hz                ->  10 240 000 Hz  (only the 10 kHz grid fits)
/// ```
pub fn snap_rate(estimate: f64, span_us: f64) -> Option<f64> {
    if !(estimate.is_finite() && estimate > 0.0 && span_us.is_finite() && span_us > 0.0) {
        return None;
    }
    let tol = (100e-6f64).max(2.0 / span_us).min(0.05);
    [1e6, 1e5, 1e4, 1e3].into_iter().find_map(|step| {
        let r = (estimate / step).round() * step;
        (r > 0.0 && ((r - estimate) / estimate).abs() < tol).then_some(r)
    })
}

/// Where the sample rate came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateSource {
    /// Derived from the header timer: `estimate_hz` is the raw estimate; `snapped` tells
    /// whether it was moved to a round value ([`snap_rate`]).
    HeaderTimer {
        /// Rate as measured from the timer, Hz.
        estimate_hz: f64,
        /// `true` if rounded to a 1 MHz … 1 kHz grid.
        snapped: bool,
    },
    /// Not enough blocks (or an implausible timer): [`FALLBACK_SAMPLE_RATE`].
    Assumed,
    /// Given by the caller ([`AidOptions::sample_rate`], `--raw-sr`).
    User,
}

impl RateSource {
    /// Text for the Info panel.
    pub fn describe(&self) -> String {
        match *self {
            RateSource::HeaderTimer {
                estimate_hz,
                snapped: true,
            } => format!(
                "derived from the header timer (measured {estimate_hz:.0} Hz, snapped to a round value; not stored in the file)"
            ),
            RateSource::HeaderTimer {
                estimate_hz,
                snapped: false,
            } => format!(
                "derived from the header timer ({estimate_hz:.0} Hz, no round value fits; not stored in the file)"
            ),
            RateSource::Assumed => format!(
                "assumed {:.0} Hz (too few blocks for the header timer; not stored in the file)",
                FALLBACK_SAMPLE_RATE
            ),
            RateSource::User => "set by the user".to_string(),
        }
    }
}

/// Why a gap exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapKind {
    /// The block counter jumped forward.
    BlockCounter,
    /// The sample counter jumped forward more than the block counter said.
    SampleCounter,
    /// One or more blocks with a bad magic / size / payload word.
    InvalidBlocks,
}

/// A hole in the recording, filled with zero samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gap {
    /// Index of the part (0-based among the files read) after which the hole is.
    pub part: u32,
    /// Block index in that part of the first valid block after the hole.
    pub file_block: u64,
    /// First zero-filled frame of the hole in the decoded signal.
    pub at_frame: u64,
    /// Blocks missing (`× 1011` zero frames).
    pub missing_blocks: u64,
    /// What revealed it.
    pub kind: GapKind,
}

/// Why decoding ended before the end of the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The block counter did not advance (same value as the block before).
    CounterRepeated,
    /// The block counter went backwards.
    CounterBackwards,
    /// The counter jumped by more than the limit.
    JumpTooLarge {
        /// Blocks missing.
        blocks: u64,
    },
    /// More invalid blocks in a row than the limit.
    TooManyInvalid,
    /// The zero-filled blocks of all gaps together would exceed the limit
    /// ([`AidOptions::max_total_fill_blocks`], and ten times the valid blocks so far): a
    /// damaged file must not make the signal arbitrarily long.
    TooMuchFill {
        /// Blocks that would be filled.
        blocks: u64,
    },
}

/// Position where decoding stopped; everything after it is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stop {
    /// Part index (0-based among the files read).
    pub part: u32,
    /// Block index in that part.
    pub file_block: u64,
    /// Reason.
    pub reason: StopReason,
}

impl Stop {
    /// Text for the Info panel.
    pub fn describe(&self, limit: u64) -> String {
        let why = match self.reason {
            StopReason::CounterRepeated => "the block counter did not advance".to_string(),
            StopReason::CounterBackwards => "the block counter went backwards".to_string(),
            StopReason::JumpTooLarge { blocks } => {
                format!("the block counter jumped over {blocks} blocks (limit {limit})")
            }
            StopReason::TooManyInvalid => {
                format!("more than {limit} invalid blocks in a row")
            }
            StopReason::TooMuchFill { blocks } => format!(
                "the gaps together would need {blocks} zero-filled blocks, more than the limit"
            ),
        };
        format!(
            "stopped at block {} of part file {}: {why}; the rest of the data is ignored",
            self.file_block,
            self.part + 1
        )
    }
}

/// Name of a recording file: `<YYYY.MM.DD-HH.MM.SS>-<device>_part<NNNN>_<offset>s.aid`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AidName {
    /// Everything before `_part<N>` (the part files of a recording share it).
    pub prefix: String,
    /// Start time `YYYY-MM-DD HH:MM:SS` from the name: **local time of the recording PC,
    /// zone unknown**.
    pub start_local: Option<String>,
    /// Part number (`part0001` → 1).
    pub part: Option<u32>,
    /// Offset of the part from the start of the recording, seconds (`_0.03s`).
    pub offset_secs: Option<f64>,
}

impl AidName {
    /// Parse a file name (with or without directory). Anything that does not match is left
    /// empty; never fails.
    pub fn parse(file_name: &str) -> AidName {
        let base = Path::new(file_name)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let stem = match base.rsplit_once('.') {
            Some((s, e)) if e.eq_ignore_ascii_case("aid") => s,
            _ => base.as_str(),
        };
        let mut n = AidName::default();
        let (prefix, rest) = match stem.rfind("_part") {
            Some(i) => (&stem[..i], Some(&stem[i + 5..])),
            None => (stem, None),
        };
        n.prefix = prefix.to_string();
        if let Some(rest) = rest {
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if !digits.is_empty() && digits.len() <= 9 {
                n.part = digits.parse().ok();
                let tail = &rest[digits.len()..];
                n.offset_secs = tail
                    .strip_prefix('_')
                    .and_then(|t| t.strip_suffix('s'))
                    .and_then(|t| t.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0);
            }
        }
        n.start_local = parse_start(prefix);
        n
    }
}

/// `2020.01.02-03.04.05-…` → `2020-01-02 03:04:05`.
fn parse_start(prefix: &str) -> Option<String> {
    let b = prefix.as_bytes();
    if b.len() < 19 || !prefix.is_char_boundary(19) {
        return None;
    }
    let s = &prefix[..19];
    let ok_shape = s.bytes().enumerate().all(|(i, c)| match i {
        4 | 7 | 13 | 16 => c == b'.',
        10 => c == b'-',
        _ => c.is_ascii_digit(),
    });
    if !ok_shape || (b.len() > 19 && b[19] != b'-') {
        return None;
    }
    let n = |r: std::ops::Range<usize>| s[r].parse::<u32>().ok();
    let (mo, d, h, mi, se) = (n(5..7)?, n(8..10)?, n(11..13)?, n(14..16)?, n(17..19)?);
    ((1..=12).contains(&mo) && (1..=31).contains(&d) && h < 24 && mi < 60 && se < 61)
        .then(|| format!("{}-{mo:02}-{d:02} {h:02}:{mi:02}:{se:02}", &s[..4]))
}

/// First and last valid block header of a part file. Invalid blocks at the end (at most
/// [`EDGE_SEARCH_BLOCKS`] are searched) are skipped and counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Edge {
    pub first: BlockHdr,
    pub last: BlockHdr,
    /// Invalid blocks after `last`.
    pub trailing_invalid: u64,
    /// Complete blocks in the file.
    pub blocks: u64,
}

pub(crate) fn edge_of_bytes(bytes: &[u8]) -> Option<Edge> {
    let blocks = (bytes.len() / BLOCK_BYTES) as u64;
    if blocks == 0 {
        return None;
    }
    let first = parse_block(bytes)?;
    for k in 0..blocks.min(EDGE_SEARCH_BLOCKS) {
        let off = ((blocks - 1 - k) * BLOCK_BYTES as u64) as usize;
        if let Some(last) = parse_block(&bytes[off..]) {
            return Some(Edge {
                first,
                last,
                trailing_invalid: k,
                blocks,
            });
        }
    }
    None
}

/// First and last valid block of the file at `path`, by positional reads of the block
/// headers (no map, no scan).
fn read_edge(path: &Path) -> Option<Edge> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let blocks = len / BLOCK_BYTES as u64;
    if blocks == 0 {
        return None;
    }
    let mut buf = [0u8; HEADER_BYTES];
    let mut at = |blk: u64| -> Option<BlockHdr> {
        f.seek(SeekFrom::Start(blk * BLOCK_BYTES as u64)).ok()?;
        f.read_exact(&mut buf).ok()?;
        parse_block(&buf)
    };
    let first = at(0)?;
    for k in 0..blocks.min(EDGE_SEARCH_BLOCKS) {
        if let Some(last) = at(blocks - 1 - k) {
            return Some(Edge {
                first,
                last,
                trailing_invalid: k,
                blocks,
            });
        }
    }
    None
}

/// How a part file continues into the next one.
#[derive(Debug, Clone, PartialEq)]
pub enum Link {
    /// The first block timer of the next part is the last timer of this one plus one block
    /// period (within [`CONTIGUITY_TOLERANCE_US`]).
    Contiguous,
    /// The timers do not join: the next part starts `us` microseconds later than the end of
    /// this one (negative: it overlaps).
    Gap {
        /// Microseconds between the end of this part and the start of the next.
        us: f64,
    },
    /// The next part number is not `this + 1`.
    MissingParts {
        /// Part number of this file.
        from: u32,
        /// Part number of the next file found.
        to: u32,
    },
    /// Not comparable (unreadable, centre frequency differs…).
    Unknown(String),
}

impl Link {
    /// Text, e.g. `contiguous`, `gap of 5000 µs`.
    pub fn describe(&self) -> String {
        match self {
            Link::Contiguous => "contiguous".to_string(),
            Link::Gap { us } if *us >= 0.0 => format!("gap of {us:.1} µs"),
            Link::Gap { us } => format!("overlap of {:.1} µs", -us),
            Link::MissingParts { from, to } => {
                format!("part(s) {}…{} missing", from + 1, to.saturating_sub(1))
            }
            Link::Unknown(m) => m.clone(),
        }
    }
}

/// Contiguity of two consecutive parts; `period_us` is one block (`1011 / rate`).
pub(crate) fn link(prev: &Edge, next: &Edge, period_us: f64) -> Link {
    if prev.last.centre != next.first.centre {
        return Link::Unknown("centre frequency differs".to_string());
    }
    // The 32-bit timer wraps every 71.6 min: take the difference as signed.
    let delta = f64::from(next.first.timer.wrapping_sub(prev.last.timer) as i32);
    // Invalid blocks at the end of the previous part were real time: the next part starts
    // after them.
    let gap = delta - period_us * (1 + prev.trailing_invalid) as f64;
    if gap.abs() <= CONTIGUITY_TOLERANCE_US {
        Link::Contiguous
    } else {
        Link::Gap { us: gap }
    }
}

/// A sibling part file of the same recording, in the same folder.
#[derive(Debug, Clone, PartialEq)]
pub struct PartEntry {
    /// The file.
    pub path: PathBuf,
    /// Its part number.
    pub part: u32,
    /// How it continues into the next entry (`None` for the last one).
    pub link_next: Option<Link>,
}

/// The part files of a recording found next to a file.
#[derive(Debug, Clone, PartialEq)]
pub struct PartsInfo {
    /// All parts, by part number.
    pub files: Vec<PartEntry>,
    /// Index of the opened file in `files`.
    pub index: usize,
    /// Part numbers that exist under more than one file name (`part0001` and `part1`):
    /// one file per number is listed (the opened one if it is among them).
    pub duplicates: Vec<u32>,
}

impl PartsInfo {
    /// `"part 2 of 3, contiguous with the previous and next part"`; where a neighbour does
    /// not join, its gap in µs is named instead.
    pub fn describe(&self) -> String {
        let mut s = self.describe_links();
        if !self.duplicates.is_empty() {
            let d: Vec<String> = self.duplicates.iter().map(u32::to_string).collect();
            s.push_str(&format!(
                "; part number(s) {} exist under more than one file name (one is used)",
                d.join(", ")
            ));
        }
        s
    }

    fn describe_links(&self) -> String {
        let n = self.files.len();
        let i = self.index;
        let mut s = format!("part {} of {n}", i + 1);
        let mut notes = Vec::new();
        if n == 1 {
            return format!("{s} (no other part files found next to it)");
        }
        if i > 0 {
            let l = self.files[i - 1].link_next.as_ref();
            notes.push(match l {
                Some(Link::Contiguous) => "contiguous with the previous part".to_string(),
                Some(l) => format!("NOT contiguous with the previous part: {}", l.describe()),
                None => "previous part unknown".to_string(),
            });
        }
        if i + 1 < n {
            let l = self.files[i].link_next.as_ref();
            notes.push(match l {
                Some(Link::Contiguous) => "contiguous with the next part".to_string(),
                Some(l) => format!("NOT contiguous with the next part: {}", l.describe()),
                None => "next part unknown".to_string(),
            });
        }
        // "contiguous with the previous part, contiguous with the next part" reads better
        // as one.
        if notes.len() == 2 && notes.iter().all(|t| t.starts_with("contiguous")) {
            return format!("{s}, contiguous with the previous and next part");
        }
        s.push_str(", ");
        s.push_str(&notes.join(", "));
        s
    }
}

/// The part files of a recording found next to a file.
struct Siblings {
    /// One file per part number, by part number; where several names give the same number
    /// (`part0001` and `part1`) the opened file wins, else the first by name.
    files: Vec<(u32, PathBuf)>,
    /// Part numbers that exist under more than one name.
    duplicates: Vec<u32>,
}

/// Part files next to `path` (same folder, same prefix, `_partNNNN_`). `None` if the name has
/// no part number or the folder cannot be read. Known limit: at most [`MAX_SIBLINGS`] files.
fn find_siblings(path: &Path) -> Option<Siblings> {
    let name = AidName::parse(&path.file_name()?.to_string_lossy());
    name.part?;
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let mut found = Vec::new();
    for e in std::fs::read_dir(dir).ok()?.flatten().take(1_000_000) {
        let fname = e.file_name().to_string_lossy().into_owned();
        if !fname.to_ascii_lowercase().ends_with(".aid") {
            continue;
        }
        let n = AidName::parse(&fname);
        if n.prefix == name.prefix
            && let Some(part) = n.part
        {
            found.push((part, e.path()));
            if found.len() >= MAX_SIBLINGS {
                break;
            }
        }
    }
    found.sort();
    let mut files: Vec<(u32, PathBuf)> = Vec::new();
    let mut duplicates = Vec::new();
    let mut k = 0;
    while k < found.len() {
        let end = found[k..].iter().take_while(|e| e.0 == found[k].0).count() + k;
        let group = &found[k..end];
        if group.len() > 1 {
            duplicates.push(group[0].0);
        }
        let pick = group
            .iter()
            .find(|e| same_path(&e.1, path))
            .unwrap_or(&group[0]);
        files.push(pick.clone());
        k = end;
    }
    Some(Siblings { files, duplicates })
}

/// `path` and the part files with the following consecutive part numbers next to it (what
/// [`AidFile::open_joined`] may read, before the contiguity check): for fingerprints of
/// joined sources.
pub fn following_parts(path: &Path) -> Vec<PathBuf> {
    let Some(sibs) = find_siblings(path) else {
        return vec![path.to_path_buf()];
    };
    let Some(at) = sibs.files.iter().position(|(_, p)| same_path(p, path)) else {
        return vec![path.to_path_buf()];
    };
    let mut out = vec![sibs.files[at].1.clone()];
    let mut prev = sibs.files[at].0;
    for (n, p) in &sibs.files[at + 1..] {
        if *n != prev + 1 {
            break;
        }
        if out.len() >= MAX_JOIN_PARTS {
            break;
        }
        out.push(p.clone());
        prev = *n;
    }
    out
}

/// A contiguous stretch of valid blocks of one part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Run {
    pub part: u32,
    /// First block in the part file.
    pub file_block: u64,
    /// First output block (gap blocks count).
    pub out_block: u64,
    pub blocks: u64,
}

/// Scans block headers in file order and builds the run table, gaps, stop, centre frequency
/// and the timer statistics. Independent of where the headers come from, so the arithmetic
/// can be tested with synthetic headers of multi-GB files.
pub(crate) struct Scanner {
    max_gap: u64,
    max_fill: u64,
    /// Blocks filled with zeros so far.
    pub filled_blocks: u64,
    pub runs: Vec<Run>,
    pub gaps: Vec<Gap>,
    pub stop: Option<Stop>,
    /// Output blocks so far (valid blocks and zero-filled gap blocks).
    pub out_blocks: u64,
    pub valid_blocks: u64,
    pub invalid_blocks: u64,
    pub trailing_invalid: u64,
    pub counter_anomalies: u64,
    pub centre: Option<u32>,
    pub centre_varies: bool,
    part: u32,
    bad_run: u64,
    bad_start: u64,
    prev: Option<(u32, u32)>,
    last_timer: Option<u32>,
    first_pos: Option<u64>,
    last_pos: u64,
    elapsed_us: u64,
}

impl Scanner {
    pub fn new(max_gap: u64, max_fill: u64) -> Scanner {
        Scanner {
            max_gap,
            max_fill,
            filled_blocks: 0,
            runs: Vec::new(),
            gaps: Vec::new(),
            stop: None,
            out_blocks: 0,
            valid_blocks: 0,
            invalid_blocks: 0,
            trailing_invalid: 0,
            counter_anomalies: 0,
            centre: None,
            centre_varies: false,
            part: 0,
            bad_run: 0,
            bad_start: 0,
            prev: None,
            last_timer: None,
            first_pos: None,
            last_pos: 0,
            elapsed_us: 0,
        }
    }

    /// Scan all complete blocks of one part file (headers are parsed in parallel chunks; the
    /// state machine runs in file order). `cancel` is polled between chunks. Call
    /// [`Scanner::end_part`] afterwards.
    pub fn scan_part(&mut self, part: u32, bytes: &[u8], cancel: &dyn Fn() -> bool) -> Result<()> {
        const CHUNK: u64 = 1 << 14;
        self.part = part;
        self.prev = None;
        self.bad_run = 0;
        let blocks = (bytes.len() / BLOCK_BYTES) as u64;
        let mut start = 0;
        while start < blocks && self.stop.is_none() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let end = (start + CHUNK).min(blocks);
            let hdrs: Vec<Option<BlockHdr>> = (start..end)
                .into_par_iter()
                .map(|i| {
                    let off = (i * BLOCK_BYTES as u64) as usize;
                    parse_block(&bytes[off..off + HEADER_BYTES])
                })
                .collect();
            for (k, h) in hdrs.into_iter().enumerate() {
                self.feed(start + k as u64, h);
                if self.stop.is_some() {
                    break;
                }
            }
            start = end;
        }
        Ok(())
    }

    /// End of a part. Invalid blocks at its end are real time: with `continues` (a contiguous
    /// part follows) they are zero-filled like any other gap, else dropped.
    pub fn end_part(&mut self, continues: bool, file_blocks: u64) {
        if self.stop.is_none() && self.bad_run > 0 {
            if continues {
                let missing = self.bad_run;
                if self.fill_allowed(missing) {
                    self.gaps.push(Gap {
                        part: self.part,
                        file_block: file_blocks,
                        at_frame: self.out_blocks * SAMPLES_PER_BLOCK as u64,
                        missing_blocks: missing,
                        kind: GapKind::InvalidBlocks,
                    });
                    self.out_blocks += missing;
                    self.filled_blocks += missing;
                } else {
                    self.stop = Some(Stop {
                        part: self.part,
                        file_block: self.bad_start,
                        reason: StopReason::TooMuchFill {
                            blocks: self.filled_blocks + missing,
                        },
                    });
                }
            } else {
                self.trailing_invalid += self.bad_run;
            }
        }
        self.bad_run = 0;
    }

    /// `true` if `missing` more zero-filled blocks stay within the limits: the ceiling, and
    /// ten times the valid blocks so far (but at least one gap of the per-gap limit).
    fn fill_allowed(&self, missing: u64) -> bool {
        let limit = self
            .max_fill
            .min(self.max_gap.max(self.valid_blocks.saturating_mul(10)));
        self.filled_blocks.saturating_add(missing) <= limit
    }

    /// One block of the current part; `None` is an invalid block.
    pub fn feed(&mut self, file_block: u64, hdr: Option<BlockHdr>) {
        if self.stop.is_some() {
            return;
        }
        let Some(h) = hdr else {
            if self.bad_run == 0 {
                self.bad_start = file_block;
            }
            self.bad_run += 1;
            self.invalid_blocks += 1;
            if self.bad_run > self.max_gap {
                self.stop = Some(Stop {
                    part: self.part,
                    file_block: self.bad_start,
                    reason: StopReason::TooManyInvalid,
                });
            }
            return;
        };
        let mut missing = 0u64;
        let mut kind = GapKind::BlockCounter;
        if let Some((pc, ps)) = self.prev {
            // The block counter decides; the sample counter can only add to it.
            let db = h.counter.wrapping_sub(pc);
            let ds = h.sample_counter.wrapping_sub(ps);
            let spb = SAMPLES_PER_BLOCK as u32;
            let by_sample = (ds >= spb && ds % spb == 0).then(|| u64::from(ds / spb));
            if ds != spb && by_sample.is_none() {
                self.counter_anomalies += 1;
            }
            let stop = |reason| Stop {
                part: self.part,
                file_block,
                reason,
            };
            if db == 0 {
                self.stop = Some(stop(StopReason::CounterRepeated));
                return;
            }
            if db > u32::MAX / 2 {
                self.stop = Some(stop(StopReason::CounterBackwards));
                return;
            }
            let mut steps = u64::from(db);
            if let Some(s) = by_sample
                && s > steps
                && s - 1 <= self.max_gap
            {
                steps = s;
                kind = GapKind::SampleCounter;
            }
            if steps - 1 > self.max_gap {
                self.stop = Some(stop(StopReason::JumpTooLarge { blocks: steps - 1 }));
                return;
            }
            missing = steps - 1;
            if !self.fill_allowed(missing) {
                self.stop = Some(stop(StopReason::TooMuchFill {
                    blocks: self.filled_blocks + missing,
                }));
                return;
            }
            if missing > 0 && kind == GapKind::BlockCounter && self.bad_run > 0 {
                kind = GapKind::InvalidBlocks;
            }
        }
        if missing > 0 {
            self.gaps.push(Gap {
                part: self.part,
                file_block,
                at_frame: self.out_blocks * SAMPLES_PER_BLOCK as u64,
                missing_blocks: missing,
                kind,
            });
            self.out_blocks += missing;
            self.filled_blocks += missing;
        }
        // Timer statistics (the 32-bit timer wraps: differences are taken modulo 2^32).
        if let Some(t) = self.last_timer {
            self.elapsed_us += u64::from(h.timer.wrapping_sub(t));
        }
        self.first_pos.get_or_insert(self.out_blocks);
        self.last_pos = self.out_blocks;
        self.last_timer = Some(h.timer);
        match self.centre {
            None => self.centre = Some(h.centre),
            Some(c) if c != h.centre => self.centre_varies = true,
            _ => {}
        }
        match self.runs.last_mut() {
            Some(r)
                if missing == 0
                    && r.part == self.part
                    && r.file_block + r.blocks == file_block
                    && r.out_block + r.blocks == self.out_blocks =>
            {
                r.blocks += 1
            }
            _ => self.runs.push(Run {
                part: self.part,
                file_block,
                out_block: self.out_blocks,
                blocks: 1,
            }),
        }
        self.prev = Some((h.counter, h.sample_counter));
        self.bad_run = 0;
        self.valid_blocks += 1;
        self.out_blocks += 1;
    }

    /// Sample rate and its source from the timer statistics.
    pub fn rate(&self) -> (f64, RateSource) {
        match self.first_pos {
            Some(f) => rate_from(self.last_pos - f, self.elapsed_us),
            None => (FALLBACK_SAMPLE_RATE, RateSource::Assumed),
        }
    }
}

/// Rate from `steps` block periods that took `elapsed_us` µs by the header timer: measured,
/// then snapped ([`snap_rate`]); [`RateSource::Assumed`] below one step, with a frozen timer
/// or an implausible result.
pub(crate) fn rate_from(steps: u64, elapsed_us: u64) -> (f64, RateSource) {
    if steps == 0 || elapsed_us == 0 {
        return (FALLBACK_SAMPLE_RATE, RateSource::Assumed);
    }
    let span = elapsed_us as f64;
    let est = SAMPLES_PER_BLOCK as f64 * steps as f64 / (span * 1e-6);
    if !(1e3..=1e10).contains(&est) {
        return (FALLBACK_SAMPLE_RATE, RateSource::Assumed);
    }
    match snap_rate(est, span) {
        Some(r) => (
            r,
            RateSource::HeaderTimer {
                estimate_hz: est,
                snapped: true,
            },
        ),
        None => (
            est.round(),
            RateSource::HeaderTimer {
                estimate_hz: est,
                snapped: false,
            },
        ),
    }
}

/// What is known about the opened file(s). Plain data (cloneable): the Open file explorer keeps
/// it as the probe result.
#[derive(Debug, Clone, PartialEq)]
pub struct AidInfo {
    /// The files read (one, or several joined parts).
    pub files: Vec<PathBuf>,
    /// Size of all files, bytes.
    pub file_len: u64,
    /// Complete 8192-byte blocks in the files.
    pub blocks: u64,
    /// Blocks that decode.
    pub valid_blocks: u64,
    /// Blocks with a bad magic / size / payload word.
    pub invalid_blocks: u64,
    /// Invalid blocks at the end of a file, dropped.
    pub trailing_invalid: u64,
    /// Bytes of partial blocks at the ends of the files, ignored.
    pub trailing_bytes: u64,
    /// Frames in the decoded signal (gaps are zero-filled and counted).
    pub frames: u64,
    /// Sample rate, Hz.
    pub sample_rate: f64,
    /// Where the rate came from.
    pub rate_source: RateSource,
    /// Centre frequency, Hz (header word 13); `None` if 0 (not set).
    pub center_hz: Option<f64>,
    /// The centre frequency changes within the file (the first block's value is given).
    pub center_varies: bool,
    /// Holes filled with zeros.
    pub gaps: Vec<Gap>,
    /// Where decoding ended early, if it did.
    pub stopped: Option<Stop>,
    /// The limit of zero-filled blocks in use.
    pub max_gap_blocks: u64,
    /// `true` for the cheap probe ([`probe_info`], [`AidFile::open_preview`]): the first and
    /// last block only; gaps, the block count and the rate are estimates.
    pub quick: bool,
    /// Blocks whose sample counter did not fit (not a multiple of 1011 apart).
    pub counter_anomalies: u64,
    /// File name fields of the first file.
    pub name: Option<AidName>,
    /// Sibling part files and their contiguity.
    pub parts: Option<PartsInfo>,
    /// Why following parts were not joined (when joining was asked).
    pub join_note: Option<String>,
}

impl AidInfo {
    /// Duration of the decoded signal, seconds.
    pub fn duration_secs(&self) -> f64 {
        self.frames as f64 / self.sample_rate
    }

    /// Blocks filled with zeros.
    pub fn missing_blocks(&self) -> u64 {
        self.gaps.iter().map(|g| g.missing_blocks).sum()
    }

    /// Rows `(label, value)` for the Info panel / `sa info`: recorder, centre frequency, rate
    /// source, blocks, gaps, name fields, parts. The sample rate, sample count and duration
    /// are rows of their own elsewhere.
    pub fn rows(&self) -> Vec<(String, String)> {
        let mut v = vec![("Recorder".to_string(), RECORDER.to_string())];
        if let Some(c) = self.center_hz {
            let mut s = crate::sigmf::hz_text(c);
            if self.center_varies {
                s.push_str(" (changes within the file; first block shown)");
            }
            v.push(("Centre frequency".into(), s));
        } else {
            v.push((
                "Centre frequency".into(),
                "not set (header word 13 is 0)".into(),
            ));
        }
        let mut src = self.rate_source.describe();
        if self.quick {
            src.push_str("; ESTIMATE from the first and last block only, the full scan refines it");
        }
        v.push(("Sample rate source".into(), src));
        let ms = SAMPLES_PER_BLOCK as f64 / self.sample_rate * 1e3;
        v.push((
            "Blocks".into(),
            format!(
                "{} of {SAMPLES_PER_BLOCK} samples ({ms:.4} ms each)",
                self.blocks
            ),
        ));
        let n = self.gaps.len();
        v.push((
            "Gaps".into(),
            if self.quick {
                "not scanned yet (found when the file is opened)".to_string()
            } else if n == 0 {
                "0 gaps".to_string()
            } else {
                format!(
                    "{n} gap{}: {} block(s) = {:.3} ms filled with zeros",
                    if n == 1 { "" } else { "s" },
                    self.missing_blocks(),
                    self.missing_blocks() as f64 * ms
                )
            },
        ));
        for (i, g) in self.gaps.iter().take(5).enumerate() {
            let why = match g.kind {
                GapKind::BlockCounter => "block counter jump",
                GapKind::SampleCounter => "sample counter jump",
                GapKind::InvalidBlocks => "invalid block(s)",
            };
            v.push((
                format!("Gap {}", i + 1),
                format!(
                    "{} block(s) at sample {} ({:.6} s), before block {} of file {}: {why}",
                    g.missing_blocks,
                    g.at_frame,
                    g.at_frame as f64 / self.sample_rate,
                    g.file_block,
                    g.part + 1
                ),
            ));
        }
        if n > 5 {
            v.push(("".into(), format!("… and {} more gaps", n - 5)));
        }
        if let Some(s) = &self.stopped {
            v.push(("Decoding stopped".into(), s.describe(self.max_gap_blocks)));
        }
        if self.invalid_blocks > 0 {
            v.push((
                "Invalid blocks".into(),
                format!(
                    "{} (bad magic / size / payload word; zero-filled unless at the end)",
                    self.invalid_blocks
                ),
            ));
        }
        if self.trailing_invalid > 0 {
            v.push((
                "Invalid blocks at the end".into(),
                format!("{} dropped", self.trailing_invalid),
            ));
        }
        if self.trailing_bytes > 0 {
            v.push((
                "Partial block ignored".into(),
                format!("{} bytes at the end", self.trailing_bytes),
            ));
        }
        if self.counter_anomalies > 0 {
            v.push((
                "Sample counter".into(),
                format!(
                    "{} block(s) whose sample counter does not advance by {SAMPLES_PER_BLOCK}",
                    self.counter_anomalies
                ),
            ));
        }
        if let Some(n) = &self.name {
            if let Some(t) = &n.start_local {
                v.push((
                    "Date/time (file name)".into(),
                    format!("{t} (local time of the recorder, zone unknown)"),
                ));
            }
            if n.part.is_some() && self.parts.is_none() {
                let mut s = format!("number {}", n.part.unwrap_or(0));
                if let Some(o) = n.offset_secs {
                    s.push_str(&format!(", offset {o} s"));
                }
                v.push(("Part (file name)".into(), s));
            }
        }
        if let Some(p) = &self.parts {
            let mut s = p.describe();
            if let Some(o) = self.name.as_ref().and_then(|n| n.offset_secs) {
                s.push_str(&format!("; offset {o} s (file name)"));
            }
            v.push(("Part".into(), s));
        }
        if self.files.len() > 1 {
            v.push((
                "Joined parts".into(),
                format!("{} files read as one signal", self.files.len()),
            ));
        }
        if let Some(n) = &self.join_note {
            v.push(("Parts not joined".into(), n.clone()));
        }
        v
    }
}

/// Options of [`AidFile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AidOptions {
    /// Most blocks of a counter jump that are zero-filled ([`MAX_GAP_BLOCKS`]).
    pub max_gap_blocks: u64,
    /// Most blocks all gaps together may fill ([`MAX_TOTAL_FILL_BLOCKS`]); decoding stops
    /// ([`StopReason::TooMuchFill`]) when exceeded.
    pub max_total_fill_blocks: u64,
    /// Sample rate to use instead of the one derived from the header timer.
    pub sample_rate: Option<f64>,
}

impl Default for AidOptions {
    fn default() -> Self {
        AidOptions {
            max_gap_blocks: MAX_GAP_BLOCKS,
            max_total_fill_blocks: MAX_TOTAL_FILL_BLOCKS,
            sample_rate: None,
        }
    }
}

#[derive(Debug)]
struct Part {
    bytes: SourceBytes,
    path: PathBuf,
}

/// An `.aid` recording (one file, or several contiguous parts) opened read-only.
#[derive(Debug)]
pub struct AidFile {
    parts: Vec<Part>,
    runs: Vec<Run>,
    info: AidInfo,
}

fn open_part(path: &Path) -> Result<Part> {
    let bytes = SourceBytes::open(path)?;
    if !is_aid_header(bytes.bytes()) {
        return Err(Error::InvalidParameter(format!(
            "{}: not an Aaronia .aid file (no 0x{MAGIC:08X} block header)",
            path.display()
        )));
    }
    Ok(Part {
        bytes,
        path: path.to_path_buf(),
    })
}

impl AidFile {
    /// Open one `.aid` file (a part of a recording is read alone; its neighbours are only
    /// described, [`AidInfo::parts`]).
    pub fn open(path: impl AsRef<Path>) -> Result<AidFile> {
        Self::open_with(path, false, &AidOptions::default())
    }

    /// Open `path` and the contiguous parts that follow it (`…_part0002_…`, `…_part0003_…`) as
    /// one signal. Following parts are joined while their part numbers are consecutive and
    /// their timers continue without a gap; at the first that does not, joining stops and
    /// [`AidInfo::join_note`] says why (nothing is guessed).
    pub fn open_joined(path: impl AsRef<Path>) -> Result<AidFile> {
        Self::open_with(path, true, &AidOptions::default())
    }

    /// [`AidFile::open`] / [`AidFile::open_joined`] with options.
    pub fn open_with(path: impl AsRef<Path>, join: bool, opts: &AidOptions) -> Result<AidFile> {
        Self::open_cancellable(path, join, opts, &|| false)
    }

    /// [`AidFile::open_with`] with a cancel check polled while the block headers are scanned
    /// (every 16 384 blocks); `true` gives [`Error::Cancelled`].
    pub fn open_cancellable(
        path: impl AsRef<Path>,
        join: bool,
        opts: &AidOptions,
        cancel: &dyn Fn() -> bool,
    ) -> Result<AidFile> {
        let path = path.as_ref();
        let first = open_part(path)?;
        let mut more = Vec::new();
        let mut note = None;
        if join {
            let follow = following_parts(path);
            let mut prev_no = AidName::parse(&path.to_string_lossy()).part;
            for p in follow.iter().skip(1) {
                match open_part(p) {
                    Ok(part) => more.push(part),
                    Err(e) => {
                        note = Some(format!("{}: {e}", p.display()));
                        break;
                    }
                }
                prev_no = AidName::parse(&p.to_string_lossy()).part;
            }
            if note.is_none()
                && let Some(n) = prev_no
                && let Some(sibs) = find_siblings(path)
                && let Some((next, _)) = sibs.files.iter().find(|(m, _)| *m > n)
            {
                note = Some(if *next == n + 1 {
                    format!(
                        "at most {MAX_JOIN_PARTS} part files are joined: the following are not read"
                    )
                } else {
                    format!(
                        "part(s) {}…{} missing: the following parts are not read",
                        n + 1,
                        next - 1
                    )
                });
            }
        }
        let mut f = Self::assemble(first, more, false, opts, cancel)?;
        if f.info.join_note.is_none() {
            f.info.join_note = note;
        }
        f.info.parts = Self::parts_info(path, f.period_us(), usize::MAX);
        Ok(f)
    }

    /// Open the given files as one signal, in this order. They must be contiguous parts of
    /// one recording; the first that is not is an error naming the gap in µs.
    pub fn open_parts(paths: &[PathBuf], opts: &AidOptions) -> Result<AidFile> {
        let (first, rest) = paths
            .split_first()
            .ok_or_else(|| Error::InvalidParameter("no .aid file given".into()))?;
        let first_part = open_part(first)?;
        let more = rest
            .iter()
            .map(|p| open_part(p))
            .collect::<Result<Vec<_>>>()?;
        let mut f = Self::assemble(first_part, more, true, opts, &|| false)?;
        f.info.parts = Self::parts_info(first, f.period_us(), usize::MAX);
        Ok(f)
    }

    /// Decode an in-memory recording (tests, embedded data).
    pub fn from_bytes(bytes: Vec<u8>, opts: &AidOptions) -> Result<AidFile> {
        Self::from_parts_bytes(vec![bytes], opts)
    }

    /// Several in-memory parts, joined like [`AidFile::open_parts`].
    pub fn from_parts_bytes(parts: Vec<Vec<u8>>, opts: &AidOptions) -> Result<AidFile> {
        let mut it = parts.into_iter().map(|b| {
            if is_aid_header(&b) {
                Ok(Part {
                    bytes: SourceBytes::Owned(b),
                    path: PathBuf::new(),
                })
            } else {
                Err(Error::InvalidParameter(
                    "not an Aaronia .aid file (no block header)".into(),
                ))
            }
        });
        let first = it
            .next()
            .ok_or_else(|| Error::InvalidParameter("no .aid data given".into()))??;
        let more = it.collect::<Result<Vec<_>>>()?;
        Self::assemble(first, more, true, opts, &|| false)
    }

    /// Scan the parts (`strict`: a part that does not continue is an error, else joining stops
    /// there with a note) and build the file.
    fn assemble(
        first: Part,
        more: Vec<Part>,
        strict: bool,
        opts: &AidOptions,
        cancel: &dyn Fn() -> bool,
    ) -> Result<AidFile> {
        let nblocks = |p: &Part| (p.bytes.bytes().len() / BLOCK_BYTES) as u64;
        let first_edge = edge_of_bytes(first.bytes.bytes());
        // The first block must be a valid one: it tells that the layout fits.
        if parse_block(first.bytes.bytes()).is_none() || nblocks(&first) == 0 {
            return Err(Error::InvalidParameter(format!(
                "{}: the first block is not a valid Aaronia .aid block (word 7 is not {PAYLOAD_WORDS}, \
                 or the file is shorter than one block): this recording uses a layout that is not known",
                first.path.display()
            )));
        }
        let mut sc = Scanner::new(opts.max_gap_blocks, opts.max_total_fill_blocks);
        sc.scan_part(0, first.bytes.bytes(), cancel)?;
        let mut cur_blocks = nblocks(&first);
        let mut parts = vec![first];
        let mut join_note = None;
        let mut prev_edge = first_edge;
        for (i, p) in more.into_iter().enumerate() {
            if sc.stop.is_some() {
                join_note = Some("decoding stopped in an earlier part".to_string());
                break;
            }
            let edge = edge_of_bytes(p.bytes.bytes());
            let period = SAMPLES_PER_BLOCK as f64 / sc.rate().0 * 1e6;
            let l = match (&prev_edge, &edge) {
                (Some(a), Some(b)) => link(a, b, period),
                _ => Link::Unknown("first or last block is not valid".into()),
            };
            if l != Link::Contiguous {
                let msg = format!(
                    "part {} does not continue the previous: {}",
                    i + 2,
                    l.describe()
                );
                if strict {
                    return Err(Error::InvalidParameter(msg));
                }
                join_note = Some(msg);
                break;
            }
            // Invalid blocks at the end of the previous part are real time: zero-filled.
            sc.end_part(true, cur_blocks);
            sc.scan_part(parts.len() as u32, p.bytes.bytes(), cancel)?;
            cur_blocks = nblocks(&p);
            prev_edge = edge;
            parts.push(p);
        }
        sc.end_part(false, cur_blocks);
        let (rate, rate_source) = match opts.sample_rate {
            Some(r) if r.is_finite() && r > 0.0 => (r, RateSource::User),
            Some(r) => {
                return Err(Error::InvalidParameter(format!(
                    "sample rate must be a positive number, got {r}"
                )));
            }
            None => sc.rate(),
        };
        let frames = sc.out_blocks * SAMPLES_PER_BLOCK as u64;
        let info = AidInfo {
            files: parts.iter().map(|p| p.path.clone()).collect(),
            file_len: parts.iter().map(|p| p.bytes.bytes().len() as u64).sum(),
            blocks: parts
                .iter()
                .map(|p| (p.bytes.bytes().len() / BLOCK_BYTES) as u64)
                .sum(),
            valid_blocks: sc.valid_blocks,
            invalid_blocks: sc.invalid_blocks,
            trailing_invalid: sc.trailing_invalid,
            trailing_bytes: parts
                .iter()
                .map(|p| (p.bytes.bytes().len() % BLOCK_BYTES) as u64)
                .sum(),
            frames,
            sample_rate: rate,
            rate_source,
            center_hz: sc.centre.filter(|&c| c != 0).map(f64::from),
            center_varies: sc.centre_varies,
            gaps: sc.gaps,
            stopped: sc.stop,
            max_gap_blocks: opts.max_gap_blocks,
            quick: false,
            counter_anomalies: sc.counter_anomalies,
            name: parts[0]
                .path
                .file_name()
                .map(|n| AidName::parse(&n.to_string_lossy())),
            parts: None,
            join_note,
        };
        Ok(AidFile {
            parts,
            runs: sc.runs,
            info,
        })
    }

    /// One block in µs at the sample rate in use.
    fn period_us(&self) -> f64 {
        SAMPLES_PER_BLOCK as f64 / self.info.sample_rate * 1e6
    }

    /// Sibling parts of `path` with the contiguity of each neighbouring pair (`None` if the
    /// name has no part number, or there are more than `max_files` part files).
    fn parts_info(path: &Path, period_us: f64, max_files: usize) -> Option<PartsInfo> {
        let sibs = find_siblings(path)?;
        if sibs.files.len() > max_files {
            return None;
        }
        let sf = &sibs.files;
        let index = sf.iter().position(|(_, p)| same_path(p, path))?;
        let edges: Vec<Option<Edge>> = sf.iter().map(|(_, p)| read_edge(p)).collect();
        let files = sf
            .iter()
            .enumerate()
            .map(|(i, (n, p))| PartEntry {
                path: p.clone(),
                part: *n,
                link_next: sf.get(i + 1).map(|(m, _)| {
                    if *m != n + 1 {
                        Link::MissingParts { from: *n, to: *m }
                    } else {
                        match (&edges[i], &edges[i + 1]) {
                            (Some(a), Some(b)) => link(a, b, period_us),
                            _ => Link::Unknown("a part file is unreadable".into()),
                        }
                    }
                }),
            })
            .collect();
        Some(PartsInfo {
            files,
            index,
            duplicates: sibs.duplicates,
        })
    }

    /// Cheap open for previews: no header scan, one run of all blocks up to the last valid
    /// one ([`probe_info`]'s estimates). Invalid blocks inside decode as noise and gaps are
    /// not zero-filled: use [`AidFile::open`] for analysis.
    pub fn open_preview(path: impl AsRef<Path>) -> Result<AidFile> {
        let path = path.as_ref();
        let part = open_part(path)?;
        let info = probe_info(path)?;
        let span = info.blocks - info.trailing_invalid;
        Ok(AidFile {
            parts: vec![part],
            runs: vec![Run {
                part: 0,
                file_block: 0,
                out_block: 0,
                blocks: span,
            }],
            info,
        })
    }

    /// What is known about the file(s).
    pub fn info(&self) -> &AidInfo {
        &self.info
    }

    /// Sample rate in use, Hz.
    pub fn sample_rate(&self) -> f64 {
        self.info.sample_rate
    }

    /// Frames of the decoded signal (zero-filled gaps included).
    pub fn frames(&self) -> u64 {
        self.info.frames
    }

    /// Number of complete blocks.
    pub fn block_count(&self) -> u64 {
        self.info.blocks
    }

    /// Frames, bytes per frame (8) and rate (U-7).
    pub fn extent(&self) -> Extent {
        Extent {
            frames: self.info.frames,
            frame_bytes: 8,
            decoded_frame_bytes: 8,
            sample_rate: self.info.sample_rate,
        }
    }

    /// Decode frames `[start, start + len)` (clamped to the signal).
    pub fn read_range(&self, start: u64, len: u64) -> Result<Samples> {
        self.read_range_with_progress(start, len, &mut |_| ControlFlow::Continue(()))
    }

    /// Decode the whole signal.
    pub fn read(&self) -> Result<Samples> {
        self.read_range(0, self.info.frames)
    }

    /// [`AidFile::read_range`] with progress (done fraction after every batch); `Break`
    /// aborts with [`Error::Cancelled`].
    pub fn read_range_with_progress(
        &self,
        start: u64,
        len: u64,
        progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    ) -> Result<Samples> {
        let s = start.min(self.info.frames);
        let e = s.saturating_add(len).min(self.info.frames);
        // `frames` is bounded by the file (valid blocks) plus the capped zero fill; a whole
        // read of a huge file is still refused above 64 GiB of samples (use a segment).
        let n = usize::try_from(e - s)
            .ok()
            .filter(|n| (*n as u64) <= MAX_READ_FRAMES)
            .ok_or_else(|| {
                Error::InvalidParameter(
                    "too many samples to decode at once: read a segment (--start / --duration)"
                        .into(),
                )
            })?;
        // One allocation, decoded in place (no Vec -> Arc copy).
        let mut a: std::sync::Arc<[Complex32]> =
            std::iter::repeat_n(Complex32::default(), n).collect();
        let out = std::sync::Arc::get_mut(&mut a).expect("new Arc is unique");
        self.decode_into(s, out, progress)?;
        Ok(Samples::Complex(a))
    }

    /// Decode into a [`Signal`] (the segment `segment`, clamped; `None`: all), with the file
    /// name, rate and format filled in.
    pub fn read_segment_with_progress(
        &self,
        segment: Option<Segment>,
        progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    ) -> Result<Signal> {
        let seg = segment.map_or(Segment::new(0, self.info.frames), |s| {
            s.clamp(self.info.frames)
        });
        let samples = self.read_range_with_progress(seg.start, seg.len, progress)?;
        let first = &self.parts[0].path;
        Ok(Signal {
            info: SignalInfo {
                sample_rate: self.info.sample_rate,
                len: samples.len(),
                kind: samples.kind(),
                source: first
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                source_path: (!first.as_os_str().is_empty()).then(|| first.clone()),
                source_format: Some("Aaronia .aid, 24 bit I/Q".to_string()),
            },
            samples,
        })
    }

    /// Decode [`AidFile::read_range`] without progress into a [`Signal`].
    pub fn read_signal(&self) -> Result<Signal> {
        self.read_segment_with_progress(None, &mut |_| ControlFlow::Continue(()))
    }

    /// Fill `out` (zeros) with the frames from `start` on.
    fn decode_into(
        &self,
        start: u64,
        out: &mut [Complex32],
        progress: &mut dyn FnMut(f32) -> ControlFlow<()>,
    ) -> Result<()> {
        let spb = SAMPLES_PER_BLOCK as u64;
        let total = out.len().max(1) as f32;
        let mut done = 0usize;
        let mut cancelled = false;
        let mut tick = |n: usize| {
            done += n;
            if progress(done as f32 / total).is_break() {
                cancelled = true;
            }
            !cancelled
        };
        let first_blk = start / spb;
        let mut ri = self
            .runs
            .partition_point(|r| r.out_block + r.blocks <= first_blk);
        let mut pos = start;
        let mut o = 0usize;
        while o < out.len() && ri < self.runs.len() {
            let r = self.runs[ri];
            let (r_start, r_end) = (r.out_block * spb, (r.out_block + r.blocks) * spb);
            if pos < r_start {
                // A gap: stays zero.
                let n = ((r_start - pos) as usize).min(out.len() - o);
                pos += n as u64;
                o += n;
                if !tick(n) {
                    break;
                }
                continue;
            }
            let n = ((r_end - pos) as usize).min(out.len() - o);
            let rel = pos - r_start;
            let bytes = self.parts[r.part as usize].bytes.bytes();
            let ok = decode_piece(
                bytes,
                r.file_block + rel / spb,
                (rel % spb) as usize,
                &mut out[o..o + n],
                &mut tick,
            );
            if !ok {
                break;
            }
            pos += n as u64;
            o += n;
            ri += 1;
        }
        if cancelled {
            return Err(Error::Cancelled);
        }
        if progress(1.0).is_break() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }
}

/// `true` if both paths name the same file: equal paths, or equal file names whose
/// canonical paths are equal (the canonicalisation is skipped for different names).
fn same_path(a: &Path, b: &Path) -> bool {
    a == b
        || a.file_name() == b.file_name()
            && match (a.canonicalize(), b.canonicalize()) {
                (Ok(x), Ok(y)) => x == y,
                _ => false,
            }
}

/// The bytes of block `blk` of a part (`u64` arithmetic; the map is at most `usize` long).
fn block_bytes(bytes: &[u8], blk: u64) -> &[u8] {
    let off = (blk * BLOCK_BYTES as u64) as usize;
    &bytes[off..off + BLOCK_BYTES]
}

/// Samples `skip .. skip + out.len()` of one block.
fn decode_block(block: &[u8], skip: usize, out: &mut [Complex32]) {
    let payload = &block[W_FIRST_SAMPLE * 4..W_FIRST_SAMPLE * 4 + SAMPLES_PER_BLOCK * 8];
    let (pairs, _) = payload.as_chunks::<8>();
    for (o, p) in out.iter_mut().zip(&pairs[skip..]) {
        let i = i32::from_le_bytes([p[0], p[1], p[2], p[3]]) >> 8;
        let q = i32::from_le_bytes([p[4], p[5], p[6], p[7]]) >> 8;
        *o = Complex32::new(i as f32 * SCALE, q as f32 * SCALE);
    }
}

/// Decode `out.len()` frames starting at sample `skip` of block `blk`; full blocks in
/// parallel batches. `tick(frames)` after every batch returns `false` to stop.
fn decode_piece(
    bytes: &[u8],
    mut blk: u64,
    skip: usize,
    out: &mut [Complex32],
    tick: &mut dyn FnMut(usize) -> bool,
) -> bool {
    const TASK_BLOCKS: usize = 64;
    let mut o = out;
    if skip > 0 {
        let take = (SAMPLES_PER_BLOCK - skip).min(o.len());
        let (head, rest) = o.split_at_mut(take);
        decode_block(block_bytes(bytes, blk), skip, head);
        blk += 1;
        o = rest;
        if !tick(take) {
            return false;
        }
    }
    let batch = SAMPLES_PER_BLOCK * TASK_BLOCKS * rayon::current_num_threads().max(1) * 4;
    while !o.is_empty() {
        let n = o.len().min(batch);
        let (head, rest) = o.split_at_mut(n);
        let base = blk;
        head.par_chunks_mut(SAMPLES_PER_BLOCK * TASK_BLOCKS)
            .enumerate()
            .for_each(|(ci, chunk)| {
                for (j, b) in chunk.chunks_mut(SAMPLES_PER_BLOCK).enumerate() {
                    let k = base + (ci * TASK_BLOCKS + j) as u64;
                    decode_block(block_bytes(bytes, k), 0, b);
                }
            });
        blk += n.div_ceil(SAMPLES_PER_BLOCK) as u64;
        o = rest;
        if !tick(n) {
            return false;
        }
    }
    true
}

/// Cheap probe for the Open file explorer and previews: the magic, the first and the last
/// valid block header (no scan of the file, no sample data, at most 64 neighbouring part
/// files). Centre frequency, block count, duration and the sample rate are **estimates**
/// ([`AidInfo::quick`]): gaps are not looked for and the rate comes from the timers of the
/// first and last block only. [`AidFile::open`] does the full scan.
pub fn probe_info(path: &Path) -> Result<AidInfo> {
    if !is_aid(path) {
        return Err(Error::InvalidParameter(format!(
            "{}: not an Aaronia .aid file (no 0x{MAGIC:08X} block header)",
            path.display()
        )));
    }
    let file_len = std::fs::metadata(path)?.len();
    let e = read_edge(path).ok_or_else(|| {
        Error::InvalidParameter(format!(
            "{}: no valid Aaronia .aid block at the start and end of the file (word 7 is not \
             {PAYLOAD_WORDS}, or the file is shorter than one block): the layout is not known",
            path.display()
        ))
    })?;
    let span = e.blocks - e.trailing_invalid;
    // The counter says how many blocks passed (gaps included), the timer how long it took.
    let by_counter = u64::from(e.last.counter.wrapping_sub(e.first.counter));
    let steps = if by_counter >= span - 1 && by_counter - (span - 1) <= MAX_TOTAL_FILL_BLOCKS {
        by_counter
    } else {
        span - 1
    };
    let elapsed = u64::from(e.last.timer.wrapping_sub(e.first.timer));
    let (rate, rate_source) = rate_from(steps, elapsed);
    let mut info = AidInfo {
        files: vec![path.to_path_buf()],
        file_len,
        blocks: e.blocks,
        valid_blocks: span,
        invalid_blocks: 0,
        trailing_invalid: e.trailing_invalid,
        trailing_bytes: file_len % BLOCK_BYTES as u64,
        frames: span * SAMPLES_PER_BLOCK as u64,
        sample_rate: rate,
        rate_source,
        center_hz: (e.first.centre != 0).then_some(f64::from(e.first.centre)),
        center_varies: e.first.centre != e.last.centre,
        gaps: Vec::new(),
        stopped: None,
        max_gap_blocks: MAX_GAP_BLOCKS,
        quick: true,
        counter_anomalies: 0,
        name: path
            .file_name()
            .map(|n| AidName::parse(&n.to_string_lossy())),
        parts: None,
        join_note: None,
    };
    info.parts = AidFile::parts_info(path, SAMPLES_PER_BLOCK as f64 / rate * 1e6, 64);
    Ok(info)
}

/// Bounded preview read of an `.aid` recording (see [`crate::read_strided`]): column `c`
/// covers frames `[c·T/C, (c+1)·T/C)`; if all frames fit in `plan.budget_bytes` (8 bytes per
/// frame) every frame is read, otherwise each column reads the start of its span.
pub fn read_strided(
    file: &AidFile,
    plan: &crate::ReadPlan,
    cancel: &dyn Fn() -> bool,
) -> Result<crate::StridedRead> {
    let total = file.frames();
    let fb = 8u64;
    let mut out = crate::StridedRead {
        chunks: Vec::new(),
        starts: Vec::new(),
        total_frames: total,
        bytes_read: 0,
        whole: true,
    };
    if total == 0 {
        return Ok(out);
    }
    let min_frames = plan.min_frames.max(1) as u64;
    let cols = (plan.columns.max(1) as u64)
        .min(total / min_frames)
        .min(plan.budget_bytes / (min_frames * fb))
        .max(1);
    out.whole = total * fb <= plan.budget_bytes;
    let per_col = if out.whole {
        u64::MAX
    } else {
        (plan.budget_bytes / cols / fb).max(min_frames)
    };
    for c in 0..cols {
        if cancel() {
            return Err(Error::Cancelled);
        }
        let s = c * total / cols;
        let e = (c + 1) * total / cols;
        let n = (e - s).min(per_col);
        out.chunks.push(file.read_range(s, n)?);
        out.starts.push(s);
        out.bytes_read += n * fb;
    }
    if !out.whole {
        out.whole = per_col >= total.div_ceil(cols);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
