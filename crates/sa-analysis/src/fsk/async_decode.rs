//! Asynchronous character decoder (D-33): start / stop framing of a bit stream (one bit per
//! symbol, as the bit viewer holds it) into ITA-2 (Baudot) or ASCII characters.
//!
//! * Framing ([`decode`]): a start bit (0; 1 with Polarity inverted), N data bits (5 ITA-2,
//!   7 / 8 ASCII), an optional parity bit (ASCII: even / odd / mark / space) and the stop
//!   bits (1, 1.5 or 2). The framer resynchronises on every start-bit edge: after a frame it
//!   looks for the next 1 → 0 transition at or after the end of the stop bits (idle mark
//!   between characters is skipped; the stream start counts as mark). With one sample per
//!   bit, 1.5 stop bits make the characters 7 and 8 bits long in turn (7.5 on average), so
//!   a fixed step would drift; the stop check needs `⌊stop⌋` mark samples (1 for 1.5 stop
//!   bits), and the mean gap between back-to-back characters is reported
//!   ([`AsyncDecode::mean_stop`]). Where the framing is not known (the stream start, after
//!   a framing error) the framer chooses among the start edges within one frame by looking
//!   ahead: the one whose next 6 frames (a contiguous chain) have the most good stop bits;
//!   a start without a mark before it (bit 0, the end of the bad frame) only if its own
//!   frame is good, so a long run of space gives no frames.
//! * Data bits LSB first (default) or MSB first.
//! * ITA-2 with the LTRS / FIGS shift state ([`Figures::Ita2`] international figures or the
//!   US-TTY variant), CR / LF to line breaks (CR LF, LF CR and CR CR LF give one), BELL and WRU as
//!   `<BEL>` / `<WRU>`, an optional unshift on space.
//! * Errors (stop bit not mark, parity error) do not stop the decoding: the character is
//!   replaced by [`ERROR_CHAR`], counted, and the framer resynchronises (look-ahead above).
//!   Every frame records the bit index of its start bit and its place in the text
//!   ([`DecodedChar`]), so a UI links the text and the bits.
//! * [`auto_detect`]: tries the framings (ITA-2, 7, 7 + 1, 8 + 1 bits) × polarity with 1 and
//!   2 stop samples, ranks them by their framing error rate, then decides the parity from
//!   the bit after the data and 1 vs 1.5 stop bits from the spacing of back-to-back
//!   characters.
//!
//! Accuracy: on a clean stream (one sample per bit, no bit errors) every character is
//! decoded and no error is counted, whatever the idle time between characters; a bit error
//! in a stop bit (or, with parity, anywhere in the character) is counted as an error.

use serde::{Deserialize, Serialize};

use super::bitview::ITA2_LTRS;

/// Character that replaces a frame with a framing or parity error in the text.
pub const ERROR_CHAR: char = '\u{FFFD}';
/// Character of a valid code without a printable form (an ASCII control code, an ITA-2
/// figures position reserved for national use).
pub const BLANK_CHAR: char = '·';
/// [`auto_detect`] ranks the setups on at most this many bits from the start of the stream.
pub const AUTO_MAX_BITS: usize = 2_000_000;

/// Character code (data bits per character).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AsyncCode {
    /// ITA-2 (Baudot), 5 data bits, LTRS / FIGS shifts.
    #[default]
    Ita2,
    /// ASCII, 7 data bits.
    Ascii7,
    /// ASCII, 8 data bits.
    Ascii8,
}

impl AsyncCode {
    pub const ALL: [AsyncCode; 3] = [AsyncCode::Ita2, AsyncCode::Ascii7, AsyncCode::Ascii8];

    /// Data bits per character.
    pub fn data_bits(self) -> usize {
        match self {
            AsyncCode::Ita2 => 5,
            AsyncCode::Ascii7 => 7,
            AsyncCode::Ascii8 => 8,
        }
    }

    /// Name in the UI ("ITA-2", "ASCII 7", "ASCII 8").
    pub fn name(self) -> &'static str {
        match self {
            AsyncCode::Ita2 => "ITA-2",
            AsyncCode::Ascii7 => "ASCII 7",
            AsyncCode::Ascii8 => "ASCII 8",
        }
    }

    /// Parse `ita2` / `baudot` / `ascii7` / `ascii8` (case and `-` / space ignored).
    pub fn parse(s: &str) -> Option<AsyncCode> {
        let s: String = s
            .chars()
            .filter(|c| !matches!(c, '-' | ' ' | '_'))
            .collect::<String>()
            .to_ascii_lowercase();
        match s.as_str() {
            "ita2" | "baudot" | "5" => Some(AsyncCode::Ita2),
            "ascii7" | "7" => Some(AsyncCode::Ascii7),
            "ascii8" | "ascii" | "8" => Some(AsyncCode::Ascii8),
            _ => None,
        }
    }
}

/// Parity bit after the data bits (ASCII only; ITA-2 has none).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Parity {
    #[default]
    None,
    /// Data and parity bits hold an even number of ones.
    Even,
    /// Data and parity bits hold an odd number of ones.
    Odd,
    /// Parity bit always 1.
    Mark,
    /// Parity bit always 0.
    Space,
}

impl Parity {
    pub const ALL: [Parity; 5] = [
        Parity::None,
        Parity::Even,
        Parity::Odd,
        Parity::Mark,
        Parity::Space,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Parity::None => "None",
            Parity::Even => "Even",
            Parity::Odd => "Odd",
            Parity::Mark => "Mark",
            Parity::Space => "Space",
        }
    }

    /// Letter of the `8N1` notation.
    pub fn letter(self) -> char {
        match self {
            Parity::None => 'N',
            Parity::Even => 'E',
            Parity::Odd => 'O',
            Parity::Mark => 'M',
            Parity::Space => 'S',
        }
    }

    /// Parse `none` / `even` / `odd` / `mark` / `space` (or `n e o m s`).
    pub fn parse(s: &str) -> Option<Parity> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "n" => Some(Parity::None),
            "even" | "e" => Some(Parity::Even),
            "odd" | "o" => Some(Parity::Odd),
            "mark" | "m" => Some(Parity::Mark),
            "space" | "s" => Some(Parity::Space),
            _ => None,
        }
    }

    /// The parity bit is right for `ones` ones in the data and parity bit `p`.
    fn ok(self, ones: u32, p: u8) -> bool {
        match self {
            Parity::None => true,
            Parity::Even => (ones + u32::from(p)).is_multiple_of(2),
            Parity::Odd => !(ones + u32::from(p)).is_multiple_of(2),
            Parity::Mark => p == 1,
            Parity::Space => p == 0,
        }
    }

    /// Parity bit to send after data with `ones` ones.
    fn bit(self, ones: u32) -> u8 {
        match self {
            Parity::None | Parity::Space => 0,
            Parity::Mark => 1,
            Parity::Even => (ones % 2) as u8,
            Parity::Odd => 1 - (ones % 2) as u8,
        }
    }
}

/// Stop bits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StopBits {
    One,
    /// 1.5 stop bits (ITA-2 teleprinters): 7.5-bit characters.
    #[default]
    OneHalf,
    Two,
}

impl StopBits {
    pub const ALL: [StopBits; 3] = [StopBits::One, StopBits::OneHalf, StopBits::Two];

    /// Length in bits.
    pub fn bits(self) -> f64 {
        match self {
            StopBits::One => 1.0,
            StopBits::OneHalf => 1.5,
            StopBits::Two => 2.0,
        }
    }

    /// Mark samples the framer requires (one sample per bit): `⌊stop⌋`.
    pub fn samples(self) -> usize {
        match self {
            StopBits::One | StopBits::OneHalf => 1,
            StopBits::Two => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            StopBits::One => "1",
            StopBits::OneHalf => "1.5",
            StopBits::Two => "2",
        }
    }

    /// Parse `1` / `1.5` / `2`.
    pub fn parse(s: &str) -> Option<StopBits> {
        match s.trim() {
            "1" => Some(StopBits::One),
            "1.5" | "1,5" => Some(StopBits::OneHalf),
            "2" => Some(StopBits::Two),
            _ => None,
        }
    }
}

/// ITA-2 figures table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Figures {
    /// International ITA-2: S = `'`, J = BELL, D = WRU, Z = `+`, V = `=`; F, G, H are
    /// national positions (shown as [`BLANK_CHAR`]).
    #[default]
    Ita2,
    /// US-TTY: S = BELL, J = `'`, D = `$`, F = `!`, G = `&`, H = `#`, Z = `"`, V = `;`.
    UsTty,
}

impl Figures {
    pub fn name(self) -> &'static str {
        match self {
            Figures::Ita2 => "ITA-2",
            Figures::UsTty => "US-TTY",
        }
    }
}

/// Decoder settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct AsyncParams {
    pub code: AsyncCode,
    pub stop: StopBits,
    /// ASCII only (ignored for ITA-2).
    pub parity: Parity,
    /// Polarity inverted: start bit 1, stop bits 0.
    pub invert: bool,
    /// Data bits MSB first (default LSB first).
    pub msb_first: bool,
    /// ITA-2 figures table.
    pub figures: Figures,
    /// ITA-2: a space in FIGS returns to LTRS.
    pub unshift_on_space: bool,
}

impl Default for AsyncParams {
    /// ITA-2, 1.5 stop bits, normal polarity, LSB first.
    fn default() -> Self {
        AsyncParams {
            code: AsyncCode::Ita2,
            stop: StopBits::OneHalf,
            parity: Parity::None,
            invert: false,
            msb_first: false,
            figures: Figures::Ita2,
            unshift_on_space: false,
        }
    }
}

impl AsyncParams {
    /// Parity in effect (None for ITA-2).
    pub fn effective_parity(&self) -> Parity {
        if self.code == AsyncCode::Ita2 {
            Parity::None
        } else {
            self.parity
        }
    }

    /// Bits of a character without the stop bits: start, data, parity.
    pub fn head_bits(&self) -> usize {
        1 + self.code.data_bits() + usize::from(self.effective_parity() != Parity::None)
    }

    /// Short description: `ITA-2 5N1.5`, `ASCII 7E1`, plus `inverted` / `MSB first`.
    pub fn label(&self) -> String {
        let mut s = format!(
            "{} {}{}{}",
            if self.code == AsyncCode::Ita2 {
                "ITA-2"
            } else {
                "ASCII"
            },
            self.code.data_bits(),
            self.effective_parity().letter(),
            self.stop.name()
        );
        if self.invert {
            s += " inverted";
        }
        if self.msb_first {
            s += " MSB first";
        }
        s
    }
}

/// Error of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CharError {
    /// A stop bit is not mark.
    Framing,
    /// The parity bit is wrong (stop bits right).
    Parity,
}

/// A decoded frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedChar {
    /// Bit index of the start bit in the stream.
    pub start: usize,
    /// Bits of the frame: start, data, parity and the required stop samples.
    pub bits: usize,
    /// Code value of the data bits.
    pub value: u32,
    pub error: Option<CharError>,
    /// Position of the character's text in [`AsyncDecode::text`], in characters (not
    /// bytes).
    pub text_start: usize,
    /// Characters of text it produced (0 for a shift, NUL, or a collapsed line break).
    pub text_len: usize,
}

/// Result of [`decode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsyncDecode {
    pub params: AsyncParams,
    pub text: String,
    /// Every frame in stream order.
    pub chars: Vec<DecodedChar>,
    pub framing_errors: usize,
    pub parity_errors: usize,
    /// Mean stop length (bits) measured between back-to-back characters (gaps between
    /// the end of a character's data / parity and the next start bit of 1 or 2 bits with
    /// 1 or 1.5 stop bits, 2 or 3 with 2); `None` when no two characters follow each other.
    pub mean_stop: Option<f64>,
}

impl AsyncDecode {
    /// Framing and parity errors.
    pub fn errors(&self) -> usize {
        self.framing_errors + self.parity_errors
    }

    /// Errors in % of the frames (0 without frames).
    pub fn error_rate(&self) -> f64 {
        if self.chars.is_empty() {
            0.0
        } else {
            100.0 * self.errors() as f64 / self.chars.len() as f64
        }
    }

    /// Index of the frame containing bit `k`.
    pub fn char_at_bit(&self, k: usize) -> Option<usize> {
        let i = self
            .chars
            .partition_point(|c| c.start <= k)
            .checked_sub(1)?;
        let c = &self.chars[i];
        (k < c.start + c.bits).then_some(i)
    }

    /// Index of the frame whose text contains character `ci` of the text (or, between
    /// characters, the last frame that produced text before it).
    pub fn char_at_text(&self, ci: usize) -> Option<usize> {
        let i = self
            .chars
            .partition_point(|c| c.text_start + c.text_len <= ci);
        if let Some(c) = self.chars.get(i)
            && c.text_len > 0
            && c.text_start <= ci
        {
            return Some(i);
        }
        self.chars[..i.min(self.chars.len())]
            .iter()
            .rposition(|c| c.text_len > 0)
    }

    /// A short report: frames, errors, %.
    pub fn summary(&self) -> String {
        format!(
            "{}: {} characters, {} errors ({:.1} %: {} framing, {} parity){}",
            self.params.label(),
            self.chars.len(),
            self.errors(),
            self.error_rate(),
            self.framing_errors,
            self.parity_errors,
            self.mean_stop.map_or(String::new(), |s| format!(
                ", mean gap {s:.2} bits between back-to-back characters"
            ))
        )
    }
}

/// A frame found by [`frames`].
#[derive(Debug, Clone, Copy)]
struct Frame {
    start: usize,
    bits: usize,
    value: u32,
    error: Option<CharError>,
    /// Ones in the data bits and the bit after them (the parity bit; 0 without parity).
    ones: u32,
    extra: u8,
}

/// Frames the framer looks ahead when it chooses where to resynchronise.
const LOOK_AHEAD: usize = 6;

/// Bits between progress reports / cancellation checks.
const PROGRESS_STEP: usize = 1 << 16;

/// The frames of `bits` (module docs); `None` when cancelled. Progress goes from `p0` to
/// `p1`.
fn frames(
    bits: &[u8],
    p: &AsyncParams,
    progress: sa_dsp::Progress<'_>,
    (p0, p1): (f32, f32),
    mut each: impl FnMut(Frame),
) -> Option<()> {
    let len = bits.len();
    let inv = u8::from(p.invert);
    let b = |i: usize| (bits[i] & 1) ^ inv;
    let n = p.code.data_bits();
    let parity = p.effective_parity();
    let head = p.head_bits();
    let stop_n = p.stop.samples();
    // A frame at `s`: its end and its first bad stop sample (`None` past the stream end).
    let frame_end = |s: usize| -> Option<(usize, Option<usize>)> {
        let end = s + head + stop_n;
        (end <= len).then(|| (end, (s + head..end).find(|&i| b(i) == 0)))
    };
    // A start edge at `i`: a space preceded by a mark (the stream start counts as mark).
    let edge = |i: usize| b(i) == 0 && (i == 0 || b(i - 1) == 1);
    let next_edge = |from: usize| (from..len).find(|&i| edge(i));
    // Candidate starts lie within one frame (plus a bit) of where the framing was lost.
    let span = head + stop_n + 1;
    // The next edge within `span` bits from `from`.
    let near_edge = |from: usize| (from..(from + span).min(len)).find(|&i| edge(i));
    // Frames with good stop bits among the next LOOK_AHEAD frames from a start at `c`,
    // framed as below (a good frame continues at the next edge after it, a bad one at the
    // next edge from its bad sample), counting only a contiguous chain: the next start must
    // lie within one frame span, so idle (or a long run of space) ends the chain and the
    // look-ahead costs O(LOOK_AHEAD · span) whatever follows.
    let look_ahead = |c: usize| -> usize {
        let (mut pos, mut good) = (Some(c), 0);
        for _ in 0..LOOK_AHEAD {
            let Some((end, bad)) = pos.and_then(frame_end) else {
                break;
            };
            good += usize::from(bad.is_none());
            pos = near_edge(bad.unwrap_or(end));
        }
        good
    };
    // Where to (re)start when the framing is not known (stream start, after a framing
    // error): of the start edges within one frame from `from` (and `extra`, the bit where
    // the next character of a contiguous stream starts, if it is a space), the one whose
    // next frames have the most good stop bits (the earliest of equals); beyond, the next
    // edge. A single bad frame (a stop or start bit hit by noise) or leading garbage does
    // not leave the framer on a false alignment that only holds for some characters (7-bit
    // text sent as 8N1: the always-0 8th bit after a letter's 1 looks like a start bit).
    let hunt = |from: usize, extra: Option<usize>| -> Option<usize> {
        // Candidates: (position, a true edge). The stream start and `extra` have no mark
        // before them seen: they are taken only if their own frame has good stop bits (a
        // run of space gives no frame).
        let mut cands: Vec<(usize, bool)> = extra
            .filter(|&e| e < len && b(e) == 0 && !edge(e))
            .map(|e| (e, false))
            .into_iter()
            .collect();
        cands.extend(
            (from..(from + span).min(len))
                .filter(|&i| edge(i))
                .map(|i| (i, i > 0)),
        );
        cands.sort_unstable();
        cands.dedup_by_key(|c| c.0);
        if let [(c, true)] = cands[..] {
            return Some(c);
        }
        // Most good frames ahead; of equals a true edge, then the earliest.
        let mut best: Option<((usize, bool), usize)> = None;
        for &(c, real) in &cands {
            if !real && frame_end(c).is_none_or(|(_, bad)| bad.is_some()) {
                continue;
            }
            let g = look_ahead(c);
            if best.is_none_or(|(k, _)| (g, real) > k) {
                best = Some(((g, real), c));
            }
            if real && g == LOOK_AHEAD {
                break;
            }
        }
        best.map(|(_, c)| c).or_else(|| next_edge(from + span))
    };
    let mut next_report = PROGRESS_STEP;
    let mut next = hunt(0, None);
    while let Some(s) = next {
        if s >= next_report {
            next_report = s + PROGRESS_STEP;
            if progress(p0 + (p1 - p0) * s as f32 / len as f32).is_break() {
                return None;
            }
        }
        let Some((end, bad_stop)) = frame_end(s) else {
            break;
        };
        let mut value = 0u32;
        let mut ones = 0u32;
        for j in 0..n {
            let v = b(s + 1 + j);
            ones += u32::from(v);
            let sh = if p.msb_first { n - 1 - j } else { j };
            value |= u32::from(v) << sh;
        }
        let extra = if parity == Parity::None {
            0
        } else {
            b(s + 1 + n)
        };
        let parity_ok = parity == Parity::None || parity.ok(ones, extra);
        let error = match (bad_stop, parity_ok) {
            (Some(_), _) => Some(CharError::Framing),
            (None, false) => Some(CharError::Parity),
            (None, true) => None,
        };
        each(Frame {
            start: s,
            bits: end - s,
            value,
            error,
            ones,
            extra,
        });
        next = match bad_stop {
            None => next_edge(end),
            Some(bad) => hunt(bad, Some(end)),
        };
    }
    Some(())
}

/// Text produced by the frames (shift state, line breaks).
struct TextSink {
    p: AsyncParams,
    text: String,
    nchars: usize,
    figs: bool,
    /// The last code (shifts and NUL aside) was an unpaired CR / LF.
    nl: Newline,
}

/// Line break state of [`TextSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Newline {
    None,
    /// A CR gave a line break (a following LF or CR adds none).
    Cr,
    /// An LF gave a line break (a following CR adds none, an LF does).
    Lf,
}

/// ITA-2 codes (first transmitted bit = LSB).
const ITA2_NULL: u32 = 0;
const ITA2_LF: u32 = 2;
const ITA2_SPACE: u32 = 4;
const ITA2_CR: u32 = 8;
const ITA2_FIGS: u32 = 27;
const ITA2_LTRS_SHIFT: u32 = 31;

/// Figures of an ITA-2 code (the codes that are the same in both cases — NUL, LF, space,
/// CR, the shifts — are handled before).
fn ita2_figure(v: u32, f: Figures) -> &'static str {
    let us = f == Figures::UsTty;
    match v {
        1 => "3",
        3 => "-",
        5 => {
            if us {
                "<BEL>"
            } else {
                "'"
            }
        }
        6 => "8",
        7 => "7",
        9 => {
            if us {
                "$"
            } else {
                "<WRU>"
            }
        }
        10 => "4",
        11 => {
            if us {
                "'"
            } else {
                "<BEL>"
            }
        }
        12 => ",",
        13 => {
            if us {
                "!"
            } else {
                "·"
            }
        }
        14 => ":",
        15 => "(",
        16 => "5",
        17 => {
            if us {
                "\""
            } else {
                "+"
            }
        }
        18 => ")",
        19 => "2",
        20 => {
            if us {
                "#"
            } else {
                "·"
            }
        }
        21 => "6",
        22 => "0",
        23 => "1",
        24 => "9",
        25 => "?",
        26 => {
            if us {
                "&"
            } else {
                "·"
            }
        }
        28 => ".",
        29 => "/",
        30 => {
            if us {
                ";"
            } else {
                "="
            }
        }
        _ => "·",
    }
}

impl TextSink {
    fn new(p: AsyncParams) -> TextSink {
        TextSink {
            p,
            text: String::new(),
            nchars: 0,
            figs: false,
            nl: Newline::None,
        }
    }

    fn push(&mut self, s: &str) {
        self.text.push_str(s);
        self.nchars += s.chars().count();
    }

    fn push_char(&mut self, c: char) {
        self.text.push(c);
        self.nchars += 1;
    }

    /// CR: a line break, unless it completes a pair (LF CR) or repeats a CR (CR CR LF).
    fn cr(&mut self) {
        match self.nl {
            Newline::Cr => {}
            Newline::Lf => self.nl = Newline::None,
            Newline::None => {
                self.push_char('\n');
                self.nl = Newline::Cr;
            }
        }
    }

    /// LF: a line break, unless it completes a pair (CR LF); LF LF gives two.
    fn lf(&mut self) {
        if self.nl == Newline::Cr {
            self.nl = Newline::None;
        } else {
            self.push_char('\n');
            self.nl = Newline::Lf;
        }
    }

    /// Add a frame; returns `(text_start, text_len)`.
    fn add(&mut self, f: &Frame) -> (usize, usize) {
        let start = self.nchars;
        if f.error.is_some() {
            self.push_char(ERROR_CHAR);
            self.nl = Newline::None;
            return (start, 1);
        }
        let v = f.value;
        match self.p.code {
            AsyncCode::Ita2 => match v {
                ITA2_NULL => {}
                ITA2_LTRS_SHIFT => self.figs = false,
                ITA2_FIGS => self.figs = true,
                ITA2_CR => self.cr(),
                ITA2_LF => self.lf(),
                ITA2_SPACE => {
                    self.push_char(' ');
                    self.nl = Newline::None;
                    if self.p.unshift_on_space {
                        self.figs = false;
                    }
                }
                _ => {
                    if self.figs {
                        self.push(ita2_figure(v, self.p.figures));
                    } else {
                        self.push_char(ITA2_LTRS[v as usize & 31]);
                    }
                    self.nl = Newline::None;
                }
            },
            AsyncCode::Ascii7 | AsyncCode::Ascii8 => match v {
                0 => {}
                0x0D => self.cr(),
                0x0A => self.lf(),
                _ => {
                    match v {
                        0x09 => self.push_char('\t'),
                        0x07 => self.push("<BEL>"),
                        0x20..=0x7E | 0xA0..=0xFF => {
                            self.push_char(char::from_u32(v).unwrap_or(BLANK_CHAR))
                        }
                        _ => self.push_char(BLANK_CHAR),
                    }
                    self.nl = Newline::None;
                }
            },
        }
        (start, self.nchars - start)
    }
}

/// Mean stop length from the frame starts: gaps between the end of the head (start, data,
/// parity) and the next start bit of `stop_n` … `stop_n + 1` bits.
fn mean_stop(starts: &[usize], head: usize, stop_n: usize) -> Option<f64> {
    let (mut s, mut n) = (0usize, 0usize);
    for w in starts.windows(2) {
        let gap = w[1] - w[0] - head;
        if (stop_n..=stop_n + 1).contains(&gap) {
            s += gap;
            n += 1;
        }
    }
    (n > 0).then_some(s as f64 / n as f64)
}

/// Decode `bits` (one bit per symbol, 0/1 per byte) with `p` (module docs).
pub fn decode(bits: &[u8], p: &AsyncParams) -> AsyncDecode {
    decode_with(bits, p, &sa_dsp::progress::no_progress).unwrap_or_else(|| unreachable!())
}

/// [`decode`] with progress / cancellation (`None` when cancelled).
pub fn decode_with(
    bits: &[u8],
    p: &AsyncParams,
    progress: sa_dsp::Progress<'_>,
) -> Option<AsyncDecode> {
    let mut sink = TextSink::new(*p);
    let mut chars = Vec::new();
    let (mut fe, mut pe) = (0, 0);
    frames(bits, p, progress, (0.0, 1.0), |f| {
        match f.error {
            Some(CharError::Framing) => fe += 1,
            Some(CharError::Parity) => pe += 1,
            None => {}
        }
        let (text_start, text_len) = sink.add(&f);
        chars.push(DecodedChar {
            start: f.start,
            bits: f.bits,
            value: f.value,
            error: f.error,
            text_start,
            text_len,
        });
    })?;
    let starts: Vec<usize> = chars.iter().map(|c| c.start).collect();
    let _ = progress(1.0);
    Some(AsyncDecode {
        params: *p,
        text: sink.text,
        mean_stop: mean_stop(&starts, p.head_bits(), p.stop.samples()),
        chars,
        framing_errors: fe,
        parity_errors: pe,
    })
}

/// A setup tried by [`auto_detect`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutoCandidate {
    pub params: AsyncParams,
    pub frames: usize,
    /// Stop-bit errors (the ranking).
    #[serde(default)]
    pub framing_errors: usize,
    /// Framing and parity errors.
    pub errors: usize,
    /// `errors` in % of the frames.
    pub error_rate: f64,
}

impl AutoCandidate {
    /// Framing errors in % of the frames.
    pub fn framing_rate(&self) -> f64 {
        if self.frames == 0 {
            100.0
        } else {
            100.0 * self.framing_errors as f64 / self.frames as f64
        }
    }
}

/// Result of [`auto_detect`]: the setups, best first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoDetect {
    pub candidates: Vec<AutoCandidate>,
    /// Bits the ranking used (at most [`AUTO_MAX_BITS`]).
    pub bits_used: usize,
}

impl AutoDetect {
    /// The best setup.
    pub fn best(&self) -> Option<&AutoCandidate> {
        self.candidates.first()
    }
}

/// Framings [`auto_detect`] tries: the code and whether a bit follows the data (7 + 1 is
/// also 8 data bits without parity).
const FRAMINGS: [(AsyncCode, bool); 4] = [
    (AsyncCode::Ita2, false),
    (AsyncCode::Ascii7, false),
    (AsyncCode::Ascii7, true),
    (AsyncCode::Ascii8, true),
];

/// A parity whose error rate on the bit after the data is below this is taken (random data
/// give ≈ 50 %); otherwise that bit is data (7 + 1 → 8N) or the lowest-rate parity (8 + 1).
const PARITY_MAX_RATE: f64 = 0.25;

/// Order of preference among setups with comparable framing error rates: the shortest
/// framing that explains the stream (7N2 data also frame as 7 + 1 bits), normal polarity.
fn preference(p: &AsyncParams) -> usize {
    let rank = match (p.code, p.effective_parity()) {
        (AsyncCode::Ita2, _) => 0,
        (AsyncCode::Ascii7, Parity::None) => 1,
        (AsyncCode::Ascii7, _) | (AsyncCode::Ascii8, Parity::None) => 2,
        (AsyncCode::Ascii8, _) => 3,
    };
    2 * rank + usize::from(p.invert)
}

/// Framing statistics of one setup.
struct Pass {
    starts: Vec<usize>,
    /// Stop bits of each frame good.
    ok: Vec<bool>,
    framing_errors: usize,
    /// `(ones, extra)` of the frames with good stop bits.
    good: Vec<(u32, u8)>,
}

impl Pass {
    fn run(
        bits: &[u8],
        p: &AsyncParams,
        progress: sa_dsp::Progress<'_>,
        span: (f32, f32),
    ) -> Option<Pass> {
        let mut out = Pass {
            starts: Vec::new(),
            ok: Vec::new(),
            framing_errors: 0,
            good: Vec::new(),
        };
        frames(bits, p, progress, span, |f| {
            out.starts.push(f.start);
            out.ok.push(f.error != Some(CharError::Framing));
            if f.error == Some(CharError::Framing) {
                out.framing_errors += 1;
            } else {
                out.good.push((f.ones, f.extra));
            }
        })?;
        Some(out)
    }

    /// Laplace-smoothed framing error rate (a setup with a handful of frames does not win by
    /// luck).
    fn smoothed(&self) -> f64 {
        (self.framing_errors as f64 + 1.0) / (self.starts.len() as f64 + 2.0)
    }
}

/// `a` is no worse than `b`, within 10 % + 0.2 points (smoothed rates).
fn comparable(a: f64, b: f64) -> bool {
    a <= b * 1.1 + 0.002
}

/// [`comparable`] plus two standard deviations of the rate `b` measured on `n` frames: two
/// framings of the same stream whose error counts differ by chance (7-bit text sent as 8N1
/// also frames inverted, with about as many errors) are ordered by [`preference`].
fn comparable_n(a: f64, b: f64, n: usize) -> bool {
    a <= b * 1.1 + 0.002 + 2.0 * (b / n.max(1) as f64).sqrt()
}

/// Stop bits from the gaps between back-to-back characters framed with one stop sample
/// (`gap` = next start − start − head, between two frames with good stop bits; only gaps of
/// 1 or 2 bits count, longer ones are idle):
/// * gaps of 1 rare (< 10 %): 2 stop bits;
/// * gaps of 1 and 2 alternating (each at least 40 %, ≥ 80 % of the consecutive pairs
///   differ): 1.5 stop bits, as they look at one bit per symbol;
/// * otherwise 1 stop bit.
///
/// A 1-stop stream with exactly one idle bit after every other character is the same bit
/// stream as a 1.5-stop one and reads as 1.5; one with at least one idle bit after every
/// character reads as 2. `None` without back-to-back characters.
fn stop_from_gaps(starts: &[usize], ok: &[bool], head: usize) -> Option<StopBits> {
    let gaps: Vec<Option<usize>> = (1..starts.len())
        .map(|i| {
            let g = starts[i] - starts[i - 1] - head;
            (ok[i - 1] && ok[i] && (1..=2).contains(&g)).then_some(g)
        })
        .collect();
    let n1 = gaps.iter().filter(|&&g| g == Some(1)).count();
    let n2 = gaps.iter().filter(|&&g| g == Some(2)).count();
    if n1 + n2 == 0 {
        return None;
    }
    if 10 * n1 < n1 + n2 {
        return Some(StopBits::Two);
    }
    let (mut pairs, mut alt) = (0usize, 0usize);
    for w in gaps.windows(2) {
        if let (Some(a), Some(b)) = (w[0], w[1]) {
            pairs += 1;
            alt += usize::from(a != b);
        }
    }
    Some(
        if 10 * n1.min(n2) >= 4 * (n1 + n2) && pairs > 0 && 10 * alt >= 8 * pairs {
            StopBits::OneHalf
        } else {
            StopBits::One
        },
    )
}

/// Auto-detect (D-33). Each framing (ITA-2 5, ASCII 7, 7 + 1, 8 + 1 bits) × polarity is
/// framed with one and with two stop samples. The stop bits come from the gaps between
/// back-to-back characters of the one-sample framing ([`stop_from_gaps`]: 1, 1.5 or 2); the
/// error rates only guard (2 stop samples more than 3× worse than one: not 2; without
/// back-to-back characters, 2 when comparable). The setups are ranked by the framing error
/// rate alone (stop bits; Laplace-smoothed), comparable ones (within 10 % + 0.2 points + two
/// standard deviations of the best rate) by
/// [`preference`]. The bit after the data then decides the parity: the one of even / odd /
/// mark / space with the lowest error rate on the frames with good stop bits, if below 25 %
/// (mark followed by one stop bit is 2 stop bits: 8M1 → 8N2, 7M1 → 7N2); otherwise 7 + 1 is
/// 8 data bits without parity (8 + 1 keeps the lowest-rate parity). So a noisy 7E1 stream
/// stays 7E1 (its parity errors count in `errors` but not in the ranking), a noisy 2-stop
/// stream stays 2-stop (the extra errors of its second stop sample do not decide), and
/// 7-bit text with the 8th bit always 0 reads as 7S1 (the same text as 8N1). 7-bit text sent
/// as 8N1 also frames cleanly inverted (the stop bit and the 8th bit, inverted, make a start
/// bit and a stop bit 9 bits later) with about as many errors under noise: the margin of
/// [`comparable_n`] leaves the choice to [`preference`] (normal polarity). Order (MSB
/// first), the figures table and unshift on space are taken from `base`. Uses the first
/// [`AUTO_MAX_BITS`] bits; `None` when cancelled; an empty list when no setup finds a frame.
pub fn auto_detect(
    bits: &[u8],
    base: &AsyncParams,
    progress: sa_dsp::Progress<'_>,
) -> Option<AutoDetect> {
    let bits = &bits[..bits.len().min(AUTO_MAX_BITS)];
    let total = (2 * FRAMINGS.len()) as f32;
    let mut out: Vec<(AutoCandidate, f64)> = Vec::new();
    for (i, (code, extra, invert)) in FRAMINGS
        .iter()
        .flat_map(|&(c, e)| [(c, e, false), (c, e, true)])
        .enumerate()
    {
        let mut p = AsyncParams {
            code,
            parity: if extra { Parity::Even } else { Parity::None },
            invert,
            stop: StopBits::One,
            ..*base
        };
        let t0 = i as f32 / total;
        let one = Pass::run(bits, &p, progress, (t0, t0 + 0.5 / total))?;
        if one.starts.is_empty() {
            continue;
        }
        let two = Pass::run(
            bits,
            &AsyncParams {
                stop: StopBits::Two,
                ..p
            },
            progress,
            (t0 + 0.5 / total, t0 + 1.0 / total),
        )?;
        // The gaps decide; the error rates only guard (2 stop samples much worse than one:
        // not 2 stop bits; without back-to-back characters, 2 when as good as one).
        let two_ok = !two.starts.is_empty() && two.smoothed() <= 3.0 * one.smoothed() + 0.05;
        let stop = match stop_from_gaps(&one.starts, &one.ok, p.head_bits()) {
            Some(StopBits::Two) if !two_ok => StopBits::One,
            Some(st) => st,
            None if two_ok && comparable(two.smoothed(), one.smoothed()) => StopBits::Two,
            None => StopBits::One,
        };
        p.stop = stop;
        let pass = if stop == StopBits::Two { two } else { one };
        let mut parity_errors = 0;
        let mut mark_errors = 0;
        if extra {
            let good = pass.good.len().max(1) as f64;
            let (best, errs) = [Parity::Even, Parity::Odd, Parity::Mark, Parity::Space]
                .into_iter()
                .map(|q| {
                    let e = pass.good.iter().filter(|&&(o, x)| !q.ok(o, x)).count();
                    (q, e)
                })
                .min_by_key(|&(_, e)| e)
                .unwrap_or((Parity::Even, 0));
            if best == Parity::Mark
                && p.stop == StopBits::One
                && (errs as f64) / good < PARITY_MAX_RATE
            {
                // An extra bit that is always mark, then one stop bit: two stop bits
                // (8M1 = 8N2, 7M1 = 7N2); its zeros count as framing errors.
                p.parity = Parity::None;
                p.stop = StopBits::Two;
                mark_errors = errs;
            } else if (errs as f64) / good < PARITY_MAX_RATE || code == AsyncCode::Ascii8 {
                p.parity = best;
                parity_errors = errs;
            } else {
                p.code = AsyncCode::Ascii8;
                p.parity = Parity::None;
            }
        }
        let n = pass.starts.len();
        let fe = pass.framing_errors + mark_errors;
        let errors = fe + parity_errors;
        out.push((
            AutoCandidate {
                params: p,
                frames: n,
                framing_errors: fe,
                errors,
                error_rate: 100.0 * errors as f64 / n as f64,
            },
            (fe as f64 + 1.0) / (n as f64 + 2.0),
        ));
    }
    let (best, best_n) = out
        .iter()
        .map(|c| (c.1, c.0.frames))
        .fold((f64::INFINITY, 0), |a, c| if c.0 < a.0 { c } else { a });
    out.sort_by(|(a, sa), (b, sb)| {
        let (ta, tb) = (
            comparable_n(*sa, best, best_n),
            comparable_n(*sb, best, best_n),
        );
        tb.cmp(&ta)
            .then_with(|| {
                if ta && tb {
                    preference(&a.params).cmp(&preference(&b.params))
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then(sa.total_cmp(sb))
            .then(preference(&a.params).cmp(&preference(&b.params)))
    });
    // The same setup from two framings (8M1 → 8N2): the better one.
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| seen.insert(c.0.params));
    let _ = progress(1.0);
    Some(AutoDetect {
        candidates: out.into_iter().map(|c| c.0).collect(),
        bits_used: bits.len(),
    })
}

/// ITA-2 codes of a text (test signals, D-33): starts in LTRS, inserts LTRS / FIGS where the
/// case changes; `\n` → CR LF, letters are upper-cased; characters without a code (in
/// [`Figures::Ita2`]) are skipped.
#[doc(hidden)]
pub fn ita2_encode(text: &str) -> Vec<u32> {
    let mut out = vec![ITA2_LTRS_SHIFT];
    let mut figs = false;
    for c in text.chars() {
        let c = c.to_ascii_uppercase();
        match c {
            '\n' => out.extend([ITA2_CR, ITA2_LF]),
            ' ' => out.push(ITA2_SPACE),
            _ => {
                if let Some(v) = (0..32u32).find(|&v| {
                    !matches!(v, ITA2_NULL | ITA2_LF | ITA2_SPACE | ITA2_CR)
                        && v != ITA2_FIGS
                        && v != ITA2_LTRS_SHIFT
                        && ITA2_LTRS[v as usize] == c
                }) {
                    if figs {
                        out.push(ITA2_LTRS_SHIFT);
                        figs = false;
                    }
                    out.push(v);
                } else if let Some(v) = (0..32u32).find(|&v| {
                    !matches!(v, ITA2_NULL | ITA2_LF | ITA2_SPACE | ITA2_CR)
                        && v != ITA2_FIGS
                        && v != ITA2_LTRS_SHIFT
                        && ita2_figure(v, Figures::Ita2).chars().eq(std::iter::once(c))
                        && c != BLANK_CHAR
                }) {
                    if !figs {
                        out.push(ITA2_FIGS);
                        figs = true;
                    }
                    out.push(v);
                }
            }
        }
    }
    out
}

/// An asynchronous bit stream of `values` framed with `p` (test signals, D-33), one sample
/// per bit: built at two samples per bit (so 1.5 stop bits are exact) and sampled at the
/// second half of each bit. Mark idle of 4 bits before, 2 after, and `idle[i % len]` extra
/// bits after character `i` (none when `idle` is empty). Inverted when `p.invert`.
#[doc(hidden)]
pub fn encode(values: &[u32], p: &AsyncParams, idle: &[usize]) -> Vec<u8> {
    let n = p.code.data_bits();
    let parity = p.effective_parity();
    let stop_halves = (2.0 * p.stop.bits()) as usize;
    let mut h: Vec<u8> = vec![1; 8];
    let bit = |h: &mut Vec<u8>, b: u8| h.extend([b, b]);
    for (i, &v) in values.iter().enumerate() {
        bit(&mut h, 0);
        let mut ones = 0;
        for j in 0..n {
            let sh = if p.msb_first { n - 1 - j } else { j };
            let b = ((v >> sh) & 1) as u8;
            ones += u32::from(b);
            bit(&mut h, b);
        }
        if parity != Parity::None {
            bit(&mut h, parity.bit(ones));
        }
        h.extend(std::iter::repeat_n(1, stop_halves));
        if !idle.is_empty() {
            h.extend(std::iter::repeat_n(1, 2 * idle[i % idle.len()]));
        }
    }
    h.extend([1; 4]);
    let inv = u8::from(p.invert);
    h.iter().skip(1).step_by(2).map(|&b| b ^ inv).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sa_dsp::progress::no_progress;
    use std::ops::ControlFlow;

    fn ita2(stop: StopBits) -> AsyncParams {
        AsyncParams {
            stop,
            ..AsyncParams::default()
        }
    }

    fn ascii(code: AsyncCode, parity: Parity, stop: StopBits) -> AsyncParams {
        AsyncParams {
            code,
            parity,
            stop,
            ..AsyncParams::default()
        }
    }

    const TEXT: &str = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 ?:().,-/+=' \
                        RYRYRY\nCQ CQ DE TEST 73\n";

    /// ITA-2 round trip with 1, 1.5 and 2 stop bits, with and without idle mark.
    #[test]
    fn ita2_round_trip_all_stops() {
        let codes = ita2_encode(TEXT);
        for stop in StopBits::ALL {
            for idle in [&[][..], &[0, 3, 0, 0, 7][..]] {
                let p = ita2(stop);
                let bits = encode(&codes, &p, idle);
                let d = decode(&bits, &p);
                assert_eq!(d.text, TEXT, "{stop:?} idle {idle:?}");
                assert_eq!(d.errors(), 0);
                assert_eq!(d.chars.len(), codes.len());
                if idle.is_empty() {
                    let m = d.mean_stop.unwrap();
                    assert!((m - stop.bits()).abs() < 0.05, "{stop:?}: {m}");
                }
            }
        }
    }

    /// The character positions point at the start bits; text ↔ bit lookups.
    #[test]
    fn positions_link_text_and_bits() {
        let p = ita2(StopBits::One);
        let codes = ita2_encode("AB");
        let bits = encode(&codes, &p, &[]);
        let d = decode(&bits, &p);
        // 4 idle bits, then LTRS (7 bits), A, B.
        let starts: Vec<usize> = d.chars.iter().map(|c| c.start).collect();
        assert_eq!(starts, vec![4, 11, 18]);
        assert!(d.chars.iter().all(|c| bits[c.start] == 0 && c.bits == 7));
        assert_eq!(d.char_at_bit(12), Some(1));
        assert_eq!(d.char_at_bit(17), Some(1));
        assert_eq!(d.char_at_bit(2), None);
        assert_eq!(d.char_at_text(0), Some(1));
        assert_eq!(d.char_at_text(1), Some(2));
        assert_eq!((d.chars[0].text_len, d.chars[2].text_start), (0, 1));
    }

    #[test]
    fn ita2_shifts_figures_and_controls() {
        let p = ita2(StopBits::OneHalf);
        // FIGS J (BELL), D (WRU), S ('), F (national), LTRS A, CR CR LF, LF.
        let codes = [27, 11, 9, 5, 13, 31, 3, 8, 8, 2, 2, 0, 3];
        let d = decode(&encode(&codes, &p, &[]), &p);
        assert_eq!(d.text, "<BEL><WRU>'·A\n\nA");
        let us = AsyncParams {
            figures: Figures::UsTty,
            ..p
        };
        let d = decode(&encode(&codes, &us, &[]), &us);
        assert_eq!(d.text, "'$<BEL>!A\n\nA");
        // LF CR is one break like CR LF; CR LF CR LF two; LF LF two.
        for (codes, want) in [
            (&[3u32, 2, 8, 3][..], "A\nA"),
            (&[3, 8, 2, 8, 2, 3], "A\n\nA"),
            (&[3, 2, 2, 3], "A\n\nA"),
            (&[3, 8, 8, 2, 3], "A\nA"),
        ] {
            assert_eq!(decode(&encode(codes, &p, &[]), &p).text, want, "{codes:?}");
        }
        // Unshift on space.
        let codes = [27, 1, 4, 1];
        assert_eq!(decode(&encode(&codes, &p, &[]), &p).text, "3 3");
        let uos = AsyncParams {
            unshift_on_space: true,
            ..p
        };
        assert_eq!(decode(&encode(&codes, &uos, &[]), &uos).text, "3 E");
    }

    #[test]
    fn ascii_7e1_8n1_and_inverted_msb_first() {
        let text = "Hello, World!\r\nline 2\tend\n";
        let vals: Vec<u32> = text.bytes().map(u32::from).collect();
        for p in [
            ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
            ascii(AsyncCode::Ascii8, Parity::None, StopBits::One),
            ascii(AsyncCode::Ascii7, Parity::Odd, StopBits::Two),
            ascii(AsyncCode::Ascii7, Parity::Mark, StopBits::One),
            AsyncParams {
                invert: true,
                msb_first: true,
                ..ascii(AsyncCode::Ascii8, Parity::Space, StopBits::OneHalf)
            },
        ] {
            let bits = encode(&vals, &p, &[0, 0, 2]);
            let d = decode(&bits, &p);
            assert_eq!(d.text, "Hello, World!\nline 2\tend\n", "{}", p.label());
            assert_eq!(d.errors(), 0, "{}", p.label());
            // Wrong parity sense: every character with a parity error.
            if p.parity == Parity::Even {
                let q = AsyncParams {
                    parity: Parity::Odd,
                    ..p
                };
                let d = decode(&bits, &q);
                assert_eq!(d.parity_errors, vals.len());
                assert!(d.text.chars().all(|c| c == ERROR_CHAR));
            }
        }
    }

    /// Flipped stop bits are counted, marked, and the following characters still decode.
    #[test]
    fn bit_errors_give_counted_framing_errors() {
        let p = ita2(StopBits::OneHalf);
        let codes = ita2_encode(TEXT);
        let mut bits = encode(&codes, &p, &[]);
        let d0 = decode(&bits, &p);
        let hit = [10usize, 30, 50];
        for &i in &hit {
            let c = d0.chars[i];
            bits[c.start + p.head_bits()] ^= 1;
        }
        let d = decode(&bits, &p);
        // Each flipped stop bit is an error; the 0 may start a false frame before the
        // framer is back in step (at most a couple of frames per hit).
        assert!((3..=9).contains(&d.framing_errors), "{}", d.summary());
        for &i in &hit {
            let c = d
                .chars
                .iter()
                .find(|c| c.start == d0.chars[i].start)
                .unwrap();
            assert_eq!(c.error, Some(CharError::Framing));
        }
        assert_eq!(
            d.text.chars().filter(|&c| c == ERROR_CHAR).count(),
            d.errors()
        );
        // Resynchronised: the end of the text is intact.
        assert!(d.text.ends_with("CQ CQ DE TEST 73\n"), "{}", d.text);
        assert!(d.error_rate() > 0.0 && d.error_rate() < 10.0);
    }

    /// A stream cut in the middle of a character, leading junk, and empty / all-mark input.
    #[test]
    fn edges_and_degenerate_input() {
        let p = ita2(StopBits::One);
        assert!(decode(&[], &p).chars.is_empty());
        assert!(decode(&[1; 100], &p).chars.is_empty());
        assert!(decode(&[0; 100], &p).chars.is_empty());
        let codes = ita2_encode("RY");
        let bits = encode(&codes, &p, &[]);
        let d = decode(&bits[..bits.len() - 4], &p);
        assert_eq!(d.text, "R");
        let d = decode(&bits[6..], &p);
        assert!(d.text.ends_with('Y'));
    }

    fn rng_text(seed: u64, n: usize) -> String {
        let mut r = sa_gen::Rng::new(seed);
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ      0123456789.,?";
        (0..n)
            .map(|_| alpha[(r.next_u64() % alpha.len() as u64) as usize] as char)
            .collect()
    }

    /// Auto-detect finds the setup the stream was framed with.
    #[test]
    fn auto_detect_picks_the_right_setup() {
        let text = rng_text(3, 400);
        let ita = ita2_encode(&text);
        let asc: Vec<u32> = text.bytes().map(u32::from).collect();
        let mut r = sa_gen::Rng::new(9);
        let bytes: Vec<u32> = (0..400).map(|_| (r.next_u64() & 0xFF) as u32).collect();
        let cases = [
            (ita2(StopBits::OneHalf), ita.clone()),
            (ita2(StopBits::One), ita.clone()),
            (ita2(StopBits::Two), ita.clone()),
            (
                AsyncParams {
                    invert: true,
                    ..ita2(StopBits::OneHalf)
                },
                ita.clone(),
            ),
            (
                ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One),
                asc.clone(),
            ),
            (
                ascii(AsyncCode::Ascii7, Parity::None, StopBits::One),
                asc.clone(),
            ),
            (
                ascii(AsyncCode::Ascii8, Parity::None, StopBits::One),
                bytes.clone(),
            ),
            (
                AsyncParams {
                    invert: true,
                    ..ascii(AsyncCode::Ascii8, Parity::None, StopBits::Two)
                },
                bytes.clone(),
            ),
        ];
        for (p, vals) in cases {
            // Bursts of 8 characters: within a burst 1.5 stop bits make gaps of 1 and 2 in
            // turn (short bursts with 1 idle bit between them are also 1-stop streams).
            let bits = encode(&vals, &p, &[0, 0, 0, 0, 0, 0, 0, 9]);
            let a = auto_detect(&bits, &AsyncParams::default(), &no_progress).unwrap();
            let best = a.best().unwrap();
            assert_eq!(best.params, p, "{} → {:?}", p.label(), &a.candidates[..3]);
            assert_eq!(best.errors, 0);
        }
        // 1 stop bit with mostly one idle bit after the characters: 2 stop samples fail on
        // the characters without idle, so 1 stop bit; the gaps do not alternate, so not 1.5.
        for idle in [&[1, 1, 1, 0][..], &[1, 1, 0], &[1, 1, 1, 1, 1, 0, 2]] {
            let p = ita2(StopBits::One);
            let bits = encode(&ita, &p, idle);
            let a = auto_detect(&bits, &AsyncParams::default(), &no_progress).unwrap();
            let best = a.best().unwrap();
            assert_eq!(best.params, p, "idle {idle:?} → {:?}", &a.candidates[..3]);
            assert_eq!(best.errors, 0);
        }
        // Noisy 7E1 (bit error rate 0.2 … 1 %): still 7E1 (parity errors do not push it
        // to 8N1), framing errors far below the other setups'.
        let p = ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One);
        let clean = encode(&asc, &p, &[]);
        for (ber, seed) in [(0.002, 1u64), (0.005, 2), (0.01, 3), (0.01, 4)] {
            let mut r = sa_gen::Rng::new(seed);
            let bits: Vec<u8> = clean
                .iter()
                .map(|&b| b ^ u8::from(r.uniform() < ber))
                .collect();
            let a = auto_detect(&bits, &AsyncParams::default(), &no_progress).unwrap();
            let best = a.best().unwrap();
            assert_eq!(best.params, p, "BER {ber} → {:?}", &a.candidates[..3]);
            assert!(best.framing_rate() < 10.0, "{best:?}");
        }
        // 7-bit text with 8 data bits (8th bit 0): read as 7S1, the same text.
        let p8 = ascii(AsyncCode::Ascii8, Parity::None, StopBits::One);
        let bits = encode(&asc, &p8, &[]);
        let a = auto_detect(&bits, &AsyncParams::default(), &no_progress).unwrap();
        let best = a.best().unwrap().params;
        assert_eq!((best.code, best.parity), (AsyncCode::Ascii7, Parity::Space));
        assert_eq!(decode(&bits, &best).text, decode(&bits, &p8).text);
        // Noisy 2 stop bits (ITA-2 5N2, ASCII 8N2 at 0.5 / 1 % bit errors): each flipped
        // second stop bit is an extra framing error of the 2-sample framing, but the gaps
        // still say 2 (not 5N1 / 8M1).
        let mut r = sa_gen::Rng::new(11);
        let ita800: Vec<u32> = (0..800)
            .map(|_| [1u32, 3, 5, 6, 7, 9, 10, 12, 16, 18, 24][(r.next_u64() % 11) as usize])
            .collect();
        let bytes800: Vec<u32> = (0..800).map(|_| (r.next_u64() & 0xFF) as u32).collect();
        for (p, vals) in [
            (ita2(StopBits::Two), &ita800),
            (
                ascii(AsyncCode::Ascii8, Parity::None, StopBits::Two),
                &bytes800,
            ),
        ] {
            let clean = encode(vals, &p, &[]);
            for (ber, seed) in [(0.005, 5u64), (0.01, 6), (0.01, 7)] {
                let mut r = sa_gen::Rng::new(seed);
                let bits: Vec<u8> = clean
                    .iter()
                    .map(|&b| b ^ u8::from(r.uniform() < ber))
                    .collect();
                let a = auto_detect(&bits, &AsyncParams::default(), &no_progress).unwrap();
                let best = a.best().unwrap();
                assert_eq!(best.params, p, "BER {ber} → {:?}", &a.candidates[..3]);
            }
        }
        // Random bits: no setup frames cleanly.
        let mut r = sa_gen::Rng::new(1);
        let noise: Vec<u8> = (0..6000).map(|_| (r.next_u64() & 1) as u8).collect();
        let a = auto_detect(&noise, &AsyncParams::default(), &no_progress).unwrap();
        assert!(a.best().unwrap().error_rate > 15.0, "{:?}", a.best());
    }

    /// 1 stop bit with one idle bit after every other character is the same bit stream as
    /// 1.5 stop bits (one sample per bit): the label 1.5 is as right as 1.
    #[test]
    fn one_stop_with_alternate_idle_is_a_one_and_half_stop_stream() {
        let codes = ita2_encode(&rng_text(7, 200));
        let a = encode(&codes, &ita2(StopBits::OneHalf), &[]);
        let b = encode(&codes, &ita2(StopBits::One), &[0, 1]);
        let n = a.len().min(b.len()) - 4;
        assert_eq!(a[..n], b[..n]);
        assert_eq!(decode(&b, &ita2(StopBits::OneHalf)).errors(), 0);
    }

    /// A long run of space (a break, carrier loss, idle read with the wrong polarity)
    /// between valid characters: one framing error where it starts, no frame inside it, the
    /// text intact on both sides; in both polarities.
    #[test]
    fn long_space_run_gives_no_frames() {
        for invert in [false, true] {
            let p = AsyncParams {
                invert,
                ..ita2(StopBits::Two)
            };
            let half = encode(&ita2_encode("RYRYRYRY"), &p, &[]);
            let space = u8::from(invert);
            let mut bits = half.clone();
            let run0 = bits.len();
            bits.extend(std::iter::repeat_n(space, 20_000));
            let run1 = bits.len();
            bits.extend(&half);
            let d = decode(&bits, &p);
            let inside: Vec<_> = d
                .chars
                .iter()
                .filter(|c| c.start > run0 && c.start < run1)
                .collect();
            assert!(inside.is_empty(), "invert {invert}: {inside:?}");
            assert_eq!(d.framing_errors, 1, "invert {invert}: {}", d.summary());
            assert_eq!(d.text, format!("RYRYRYRY{ERROR_CHAR}RYRYRYRY"));
        }
    }

    /// Bursts separated by long idle: Auto's time grows linearly with the stream (the
    /// framer's look-ahead and resynchronisation never scan the idle repeatedly). The full
    /// 2 M-bit case with its time limit is in `slow_d33_auto.rs`.
    #[test]
    fn auto_on_bursts_with_long_idle_is_linear() {
        let mut r = sa_gen::Rng::new(4);
        let mut bits = Vec::new();
        for _ in 0..10 {
            bits.extend((0..300).map(|_| (r.next_u64() & 1) as u8));
            bits.extend(std::iter::repeat_n(1u8, 20_000));
        }
        let t = std::time::Instant::now();
        let a = auto_detect(&bits, &AsyncParams::default(), &no_progress).unwrap();
        assert!(!a.candidates.is_empty());
        // Debug build on a loaded CI runner: only a gross (quadratic) slowdown fails.
        assert!(t.elapsed().as_secs_f64() < 20.0, "{:?}", t.elapsed());
    }

    #[test]
    fn cancellation() {
        let p = ita2(StopBits::OneHalf);
        let bits = encode(&ita2_encode(&rng_text(5, 30_000)), &p, &[]);
        let stop = |_: f32| ControlFlow::Break(());
        assert!(decode_with(&bits, &p, &stop).is_none());
        assert!(auto_detect(&bits, &p, &stop).is_none());
    }

    #[test]
    fn parse_names() {
        assert_eq!(AsyncCode::parse("ITA-2"), Some(AsyncCode::Ita2));
        assert_eq!(AsyncCode::parse("ascii7"), Some(AsyncCode::Ascii7));
        assert_eq!(StopBits::parse("1.5"), Some(StopBits::OneHalf));
        assert_eq!(Parity::parse("E"), Some(Parity::Even));
        assert_eq!(ita2(StopBits::OneHalf).label(), "ITA-2 5N1.5");
        assert_eq!(
            AsyncParams {
                invert: true,
                ..ascii(AsyncCode::Ascii7, Parity::Even, StopBits::One)
            }
            .label(),
            "ASCII 7E1 inverted"
        );
    }
}
