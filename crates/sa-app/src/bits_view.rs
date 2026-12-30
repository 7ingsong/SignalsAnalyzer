//! Bit stream viewer (D-30): raster of the bits with an adjustable row width (bits per row),
//! sync word search with tolerance (matches highlighted), invert / differential. Bits come
//! from PhasePlane, the FSK-2 / MFSK demodulators or a file (File → Open bit stream…, format
//! guessed or chosen).
//!
//! Analysis tools (D-30a…e): the Find period panel (Min / Max / Level %, the candidate list
//! with % of best and % agreement, the score plot with the level line; a click sets the
//! width), separate Zoom X / Zoom Y (rows down to 1 px show the column structure of long
//! streams), grid, colour schemes, Order (bit reversal inside a 5 / 7 / 8-bit code group),
//! bit slip (shift the row start by one bit, ← / →), width Step (↑ / ↓), a selection, the
//! read-out line under the raster (bit, row, column, the next bytes in hex, selection) and
//! the Hex / Text views.
//!
//! The Decoder panel (D-33, [`decoder`]): asynchronous ITA-2 / ASCII decoding of the stream
//! with the text linked to the raster.
//!
//! Nothing heavy runs on the UI thread: the transformed stream (invert / differential), the
//! period search (FFT autocorrelation) and the sync word search with its highlight mask are
//! computed in cancellable background jobs and cached; the raster texture is rebuilt only for
//! the visible cells when the view changes.

use std::sync::Arc;

use eframe::egui::{self, Color32, ColorImage, RichText, Sense, TextureHandle};
use sa_analysis::fsk::async_decode::{AsyncCode, AsyncDecode, AsyncParams, StopBits};
use sa_analysis::fsk::bitview::{
    self, BitFileFormat, Match, PeriodCandidate, PeriodParams, PeriodSearch,
};
use sa_jobs::{JobHandle, JobOutcome};

mod decoder;

/// Raster texture key: width, columns, rows, first row, offset, order (code group or 0),
/// palette, stream generation, search generation (the selection is an overlay).
type TexKey = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    BitsPalette,
    u64,
    u64,
);

/// Height of the read-out line under the raster (px).
const STATUS_H: f32 = 18.0;
/// Height of the Find period panel's list and plot (px).
const FIND_H: f32 = 150.0;
/// Candidates the Find period panel lists at most.
const FIND_N: usize = 256;

/// Transformed stream (invert / differential).
struct Stream {
    bits: Arc<Vec<u8>>,
}

/// Sync word search result: matches, pattern length and the highlight mask (0 / 1 / 2).
struct Found {
    matches: Vec<Match>,
    len: usize,
    mask: Vec<u8>,
}

/// What the main area shows (D-30d).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BitsView {
    /// The raster of bits.
    #[default]
    Bits,
    /// Rows of code groups in hex.
    Hex,
    /// Rows of characters (ASCII for 7 / 8-bit groups, ITA-2 letters for 5-bit groups).
    Text,
}

/// Colours of the raster (D-30c): two clearly different colours for 0 and 1.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum BitsPalette {
    /// Light grey ones on dark grey zeros.
    #[default]
    Grey,
    /// Amber ones on dark brown zeros.
    Amber,
    /// Light cyan ones on navy zeros.
    Ocean,
    /// Black ones on white zeros (print).
    Paper,
}

impl BitsPalette {
    const ALL: [BitsPalette; 4] = [
        BitsPalette::Grey,
        BitsPalette::Amber,
        BitsPalette::Ocean,
        BitsPalette::Paper,
    ];

    fn name(self) -> &'static str {
        match self {
            BitsPalette::Grey => "Grey",
            BitsPalette::Amber => "Amber",
            BitsPalette::Ocean => "Ocean",
            BitsPalette::Paper => "Paper",
        }
    }

    /// Colours of a zero, a one, the background and the grid.
    fn colors(self) -> [Color32; 4] {
        match self {
            BitsPalette::Grey => [
                Color32::from_gray(40),
                Color32::from_gray(230),
                Color32::from_rgb(10, 10, 30),
                Color32::from_rgba_unmultiplied(90, 110, 160, 140),
            ],
            BitsPalette::Amber => [
                Color32::from_rgb(45, 25, 5),
                Color32::from_rgb(255, 180, 40),
                Color32::from_rgb(15, 8, 0),
                Color32::from_rgba_unmultiplied(120, 80, 30, 150),
            ],
            BitsPalette::Ocean => [
                Color32::from_rgb(15, 30, 85),
                Color32::from_rgb(160, 230, 255),
                Color32::from_rgb(5, 10, 30),
                Color32::from_rgba_unmultiplied(70, 110, 170, 150),
            ],
            BitsPalette::Paper => [
                Color32::from_gray(250),
                Color32::from_gray(20),
                Color32::from_gray(200),
                Color32::from_rgba_unmultiplied(150, 150, 150, 160),
            ],
        }
    }
}

/// A bit viewer window.
pub struct BitWin {
    pub id: u64,
    pub title: String,
    pub open: bool,
    /// Document whose demodulation produced the bits (status bar); `None` for a bit file.
    pub doc: Option<sa_core::DocId>,
    raw: Arc<Vec<u8>>,
    /// Bytes of a file (re-parsed when the format is changed).
    file: Option<Arc<Vec<u8>>>,
    format: Option<BitFileFormat>,
    invert: bool,
    differential: bool,
    width: usize,
    /// Take the first suggested period as the width when it arrives.
    auto_width: bool,
    /// Zoom X: cell width (px).
    cell: u32,
    /// Zoom Y: row height (px).
    cell_h: u32,
    grid: bool,
    palette: BitsPalette,
    /// Order: reverse the bits inside each code group.
    reverse: bool,
    /// Code group (bits per character) of Order, Hex and Text.
    code: usize,
    view: BitsView,
    /// Bit slip: the rows start this many bits into the stream.
    offset: usize,
    /// Width step of −/+ and ↑/↓.
    step: usize,
    first_row: usize,
    /// Find period: range (max 0 = automatic) and level (%).
    min_period: usize,
    max_period: usize,
    level: f64,
    show_find: bool,
    pattern: String,
    errors: usize,
    inverted: bool,
    /// Selection (anchor bit, bit under the pointer), stream positions.
    sel: Option<(usize, usize)>,
    stream: Option<Stream>,
    stream_gen: u64,
    stream_job: Option<JobHandle<Stream>>,
    periods: Option<PeriodSearch>,
    period_job: Option<JobHandle<PeriodSearch>>,
    found: Option<Found>,
    found_gen: u64,
    search_job: Option<JobHandle<Result<Found, String>>>,
    /// Search requested while the stream was still being prepared.
    search_pending: bool,
    error: Option<String>,
    tex: Option<TextureHandle>,
    tex_key: Option<TexKey>,
    /// Decoder panel (D-33): shown, settings, the decoding shown and its key, the running
    /// job and its key, Auto.
    show_decode: bool,
    dec_params: AsyncParams,
    decoded: Option<Arc<decoder::Decoded>>,
    dec_key: Option<decoder::DecodeKey>,
    decode_job: Option<JobHandle<AsyncDecode>>,
    dec_job_key: Option<decoder::DecodeKey>,
    auto_job: Option<decoder::AutoJob>,
    auto_note: Option<String>,
    /// Frame highlighted in the text, the text cursor of the last frame.
    dec_hl: Option<usize>,
    dec_cursor: Option<usize>,
    /// Stream bit under the raster pointer and the visible raster rows (last frame).
    hover_bit: Option<usize>,
    raster_rows: usize,
    /// Decoded text the user asked to save ([`BitWin::take_save_request`]).
    save_request: Option<String>,
    /// Key of a decoding that was stopped or failed (not restarted by itself).
    dec_stopped: Option<decoder::DecodeKey>,
    /// Laid-out decoded text and its key (decoding, wrap width, font size, colour).
    dec_galley: Option<(decoder::GalleyKey, Arc<egui::Galley>)>,
    /// The bit file the viewer was opened from: never overwritten by a save (G-2).
    pub source: Option<std::path::PathBuf>,
}

impl std::fmt::Debug for BitWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BitWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

fn yes() -> bool {
    true
}
fn code8() -> usize {
    8
}
fn one() -> usize {
    1
}
fn two() -> usize {
    2
}
fn default_level() -> f64 {
    bitview::DEFAULT_LEVEL
}

/// Session state of a bit viewer ([`BitWin::session_state`]). Fields after `errors` were
/// added with D-30a…e: defaults let older sessions load.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BitsState {
    pub invert: bool,
    pub differential: bool,
    pub width: usize,
    pub auto_width: bool,
    /// Zoom X (cell width, px).
    pub cell: u32,
    pub first_row: usize,
    pub pattern: String,
    pub errors: usize,
    /// Zoom Y (row height, px); `None` (older sessions): square cells.
    #[serde(default)]
    pub cell_h: Option<u32>,
    #[serde(default = "yes")]
    pub grid: bool,
    #[serde(default)]
    pub palette: BitsPalette,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default = "code8")]
    pub code: usize,
    #[serde(default)]
    pub view: BitsView,
    #[serde(default)]
    pub offset: usize,
    #[serde(default = "one")]
    pub step: usize,
    #[serde(default = "two")]
    pub min_period: usize,
    /// 0: automatic ([`bitview::default_max_period`]).
    #[serde(default)]
    pub max_period: usize,
    #[serde(default = "default_level")]
    pub level: f64,
    #[serde(default)]
    pub show_find: bool,
    /// Decoder panel shown (D-33).
    #[serde(default)]
    pub show_decode: bool,
    /// Decoder settings (D-33).
    #[serde(default)]
    pub decoder: AsyncParams,
}

impl BitWin {
    /// New viewer of `bits` (0/1 per byte).
    pub fn new(id: u64, title: &str, bits: Vec<u8>) -> BitWin {
        let mut w = BitWin {
            id,
            title: format!("Bits: {title}"),
            open: true,
            doc: None,
            raw: Arc::new(bits),
            file: None,
            format: None,
            invert: false,
            differential: false,
            width: 64,
            auto_width: true,
            cell: 4,
            cell_h: 4,
            grid: true,
            palette: BitsPalette::Grey,
            reverse: false,
            code: 8,
            view: BitsView::Bits,
            offset: 0,
            step: 1,
            first_row: 0,
            min_period: 2,
            max_period: 0,
            level: bitview::DEFAULT_LEVEL,
            show_find: false,
            pattern: String::new(),
            errors: 0,
            inverted: true,
            sel: None,
            stream: None,
            stream_gen: 0,
            stream_job: None,
            periods: None,
            period_job: None,
            found: None,
            found_gen: 0,
            search_job: None,
            search_pending: false,
            error: None,
            tex: None,
            tex_key: None,
            show_decode: false,
            dec_params: AsyncParams::default(),
            decoded: None,
            dec_key: None,
            decode_job: None,
            dec_job_key: None,
            auto_job: None,
            auto_note: None,
            dec_hl: None,
            dec_cursor: None,
            hover_bit: None,
            raster_rows: 1,
            save_request: None,
            dec_stopped: None,
            dec_galley: None,
            source: None,
        };
        w.restart_stream();
        w
    }

    /// New viewer of a bit file (format guessed; selectable in the window).
    pub fn from_file(id: u64, title: &str, data: Vec<u8>) -> BitWin {
        let fmt = bitview::guess_format(&data);
        let bits = bitview::parse_bits(&data, fmt);
        let mut w = BitWin::new(id, title, bits);
        w.file = Some(Arc::new(data));
        w.format = Some(fmt);
        w
    }

    /// Settings a session stores (E-5). The bits themselves are not stored: the viewer of a
    /// demodulator reopens on the demodulator's new result.
    pub fn session_state(&self) -> BitsState {
        BitsState {
            invert: self.invert,
            differential: self.differential,
            width: self.width,
            auto_width: self.auto_width,
            cell: self.cell,
            first_row: self.first_row,
            pattern: self.pattern.clone(),
            errors: self.errors,
            cell_h: Some(self.cell_h),
            grid: self.grid,
            palette: self.palette,
            reverse: self.reverse,
            code: self.code,
            view: self.view,
            offset: self.offset,
            step: self.step,
            min_period: self.min_period,
            max_period: self.max_period,
            level: self.level,
            show_find: self.show_find,
            show_decode: self.show_decode,
            decoder: self.dec_params,
        }
    }

    /// Restore [`BitWin::session_state`].
    pub fn restore_session(&mut self, st: &BitsState) {
        let restream = st.invert != self.invert || st.differential != self.differential;
        let research = (st.min_period, st.max_period) != (self.min_period, self.max_period);
        self.invert = st.invert;
        self.differential = st.differential;
        self.width = st.width.max(1);
        self.auto_width = st.auto_width;
        self.cell = st.cell.clamp(1, 24);
        self.cell_h = st.cell_h.unwrap_or(st.cell).clamp(1, 24);
        self.first_row = st.first_row;
        self.pattern = st.pattern.clone();
        self.errors = st.errors;
        self.grid = st.grid;
        self.palette = st.palette;
        self.reverse = st.reverse;
        self.code = if bitview::CODE_GROUPS.contains(&st.code) {
            st.code
        } else {
            8
        };
        self.view = st.view;
        self.offset = st.offset;
        self.step = st.step.max(1);
        self.min_period = st.min_period.max(2);
        self.max_period = st.max_period;
        self.level = st.level.clamp(0.0, 100.0);
        self.show_find = st.show_find;
        self.show_decode = st.show_decode;
        self.dec_params = st.decoder;
        if restream {
            self.restart_stream();
        } else {
            if research {
                self.find_periods();
            }
            self.search();
        }
        self.tex_key = None;
    }

    /// No job running (screenshot mode).
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.stream_job.is_none()
            && self.period_job.is_none()
            && self.search_job.is_none()
            && !self.search_pending
            && self.decode_job.is_none()
            && self.auto_job.is_none()
            && !self.decode_wanted()
    }

    /// Screenshot mode settings (`width`, `pattern`, `errors`, `cell`, `cell_h`, `grid`,
    /// `reverse`, `code`, `view`, `offset`, `palette`, `find`, `decode`, `decode_code`
    /// (ita2 / ascii7 / ascii8), `decode_stop` (1 / 1.5 / 2)).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        let on = matches!(v, "1" | "on" | "true" | "yes");
        match k {
            "width" => {
                self.width = v.parse().unwrap_or(self.width).max(1);
                self.auto_width = false;
            }
            "pattern" => {
                self.pattern = v.to_string();
                self.search();
            }
            "errors" => {
                self.errors = v.parse().unwrap_or(0);
                self.search();
            }
            "cell" => self.cell = v.parse().unwrap_or(4u32).clamp(1, 24),
            "cell_h" | "zoom_y" => self.cell_h = v.parse().unwrap_or(4u32).clamp(1, 24),
            "grid" => self.grid = on,
            "reverse" => self.reverse = on,
            "code" => {
                let c = v.parse().unwrap_or(8);
                if bitview::CODE_GROUPS.contains(&c) {
                    self.set_code(c);
                }
            }
            "view" => {
                self.view = match v {
                    "hex" => BitsView::Hex,
                    "text" => BitsView::Text,
                    _ => BitsView::Bits,
                }
            }
            "offset" => self.offset = v.parse().unwrap_or(0),
            "palette" => {
                if let Some(p) = BitsPalette::ALL
                    .iter()
                    .find(|p| p.name().eq_ignore_ascii_case(v))
                {
                    self.palette = *p;
                }
            }
            "find" => self.show_find = on,
            "decode" => {
                self.show_decode = on;
                self.poll();
            }
            "decode_code" => {
                if let Some(c) = AsyncCode::parse(v) {
                    self.dec_params.code = c;
                    self.poll();
                }
            }
            "decode_stop" => {
                if let Some(st) = StopBits::parse(v) {
                    self.dec_params.stop = st;
                    self.poll();
                }
            }
            _ => eprintln!("unknown bit viewer key '{k}'"),
        }
    }

    /// Choose the code group: 5 bits (ITA-2, sent LSB first) switches Reverse order on,
    /// leaving 5 bits switches it off.
    fn set_code(&mut self, c: usize) {
        if c == 5 {
            self.reverse = true;
        } else if self.code == 5 {
            self.reverse = false;
        }
        self.code = c;
    }

    /// Keys of [`BitWin::apply_kv`].
    pub const KV_KEYS: [&'static str; 15] = [
        "width",
        "pattern",
        "errors",
        "cell",
        "cell_h",
        "grid",
        "reverse",
        "code",
        "view",
        "offset",
        "palette",
        "find",
        "decode",
        "decode_code",
        "decode_stop",
    ];

    /// The Decoder panel needs a decoding it has neither got nor started.
    fn decode_wanted(&self) -> bool {
        let key = Some((self.stream_gen, self.dec_params));
        self.show_decode
            && self.stream.is_some()
            && self.dec_key != key
            && self.dec_job_key != key
            && self.dec_stopped != key
    }

    /// Transform in the background (after Invert / Differential / a new format); the period
    /// search follows.
    fn restart_stream(&mut self) {
        let (raw, inv, diff) = (self.raw.clone(), self.invert, self.differential);
        self.period_job = None;
        self.stream_job = Some(sa_jobs::spawn("bit viewer: stream", move |ctx| {
            let bits = bitview::transform(&raw, inv, diff);
            ctx.check()?;
            Ok(Stream {
                bits: Arc::new(bits),
            })
        }));
        self.search_pending = !self.pattern.trim().is_empty();
    }

    /// Parameters of the Find period search for a stream of `len` bits.
    fn period_params(&self, len: usize) -> PeriodParams {
        PeriodParams {
            min: self.min_period.max(2),
            max: if self.max_period == 0 {
                bitview::default_max_period(len)
            } else {
                self.max_period.max(self.min_period.max(2))
            },
            // Level, Min and Max filter the list at once (`shown`); the job lists all.
            level: 0.0,
            n: FIND_N,
        }
    }

    /// A candidate passes Level and lies in Min…Max (filtered at once, without a new Find).
    fn shown(&self, c: &PeriodCandidate) -> bool {
        let max = if self.max_period == 0 {
            usize::MAX
        } else {
            self.max_period
        };
        c.relative >= self.level && (self.min_period..=max).contains(&c.period)
    }

    /// Period search (Find) on the current stream in the background.
    fn find_periods(&mut self) {
        let Some(st) = &self.stream else {
            return; // runs when the stream is ready
        };
        let bits = st.bits.clone();
        let params = self.period_params(bits.len());
        self.period_job = Some(sa_jobs::spawn("bit viewer: find period", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            bitview::period_search(&bits, &params, &prog).ok_or(sa_jobs::Cancelled)
        }));
    }

    fn search(&mut self) {
        if self.pattern.trim().is_empty() {
            self.found = None;
            self.found_gen += 1;
            self.error = None;
            return;
        }
        let Some(st) = &self.stream else {
            self.search_pending = true;
            return;
        };
        self.search_pending = false;
        let (bits, pat, k, inv) = (
            st.bits.clone(),
            self.pattern.clone(),
            self.errors,
            self.inverted,
        );
        self.search_job = Some(sa_jobs::spawn("bit viewer: sync word", move |ctx| {
            let p = match bitview::parse_pattern(&pat) {
                Ok(p) => p,
                Err(e) => return Ok(Err(e)),
            };
            let matches = bitview::search(&bits, &p, k, inv);
            ctx.check()?;
            let mut mask = vec![0u8; bits.len()];
            for m in &matches {
                for h in mask.iter_mut().skip(m.pos).take(p.len()) {
                    *h = if m.inverted { 2 } else { 1 };
                }
            }
            Ok(Ok(Found {
                matches,
                len: p.len(),
                mask,
            }))
        }));
    }

    fn poll(&mut self) {
        if let Some(h) = &mut self.stream_job
            && let Some(o) = h.take_result()
        {
            self.stream_job = None;
            if let JobOutcome::Done(st) = o {
                self.stream = Some(st);
                self.stream_gen += 1;
                self.find_periods();
                if self.search_pending {
                    self.search();
                }
            }
        }
        if let Some(h) = &mut self.period_job
            && let Some(o) = h.take_result()
        {
            self.period_job = None;
            if let JobOutcome::Done(ps) = o {
                if self.auto_width
                    && let Some(p) = ps.candidates.first()
                {
                    self.width = p.period;
                }
                self.auto_width = false;
                self.periods = Some(ps);
            }
        }
        if let Some(h) = &mut self.search_job
            && let Some(o) = h.take_result()
        {
            self.search_job = None;
            match o {
                JobOutcome::Done(Ok(f)) => {
                    self.found = Some(f);
                    self.error = None;
                }
                JobOutcome::Done(Err(e)) => self.error = Some(e),
                _ => {}
            }
            self.found_gen += 1;
        }
        self.poll_decode();
    }

    /// Stream position of the cell at display row `row` (absolute), column `col`
    /// (Order and bit slip applied); `None` past the end or the row.
    fn bit_at(&self, len: usize, row: usize, col: usize) -> Option<usize> {
        let w = self.width.max(1);
        let start = self.offset.checked_add(row.checked_mul(w)?)?;
        if col >= w || start >= len {
            return None;
        }
        let rw = w.min(len - start);
        if col >= rw {
            return None;
        }
        Some(start + bitview::order_index(col, rw, self.code, self.reverse))
    }

    /// Rows of the current width after the bit slip.
    fn total_rows(&self, len: usize) -> usize {
        len.saturating_sub(self.offset).div_ceil(self.width.max(1))
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.poll();
        let before = (self.invert, self.differential, self.format);
        self.toolbar(ui);
        if before != (self.invert, self.differential, self.format) {
            if before.2 != self.format
                && let (Some(f), Some(fmt)) = (&self.file, self.format)
            {
                self.raw = Arc::new(bitview::parse_bits(f, fmt));
            }
            self.restart_stream();
        }
        self.sync_row(ui);
        if self.show_find {
            self.find_panel(ui);
        }
        if self.show_decode {
            self.poll_decode();
            self.decode_panel(ui);
        }
        let Some(st) = &self.stream else {
            ui.label(RichText::new("preparing the stream…").weak());
            return;
        };
        let bits = st.bits.clone();
        match self.view {
            BitsView::Bits => self.raster(ui, &bits),
            BitsView::Hex | BitsView::Text => self.text_view(ui, &bits),
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("{} bits", self.raw.len()));
            if self.file.is_some() {
                ui.label("format");
                egui::ComboBox::from_id_salt(("bits_fmt", self.id))
                    .width(70.0)
                    .selected_text(match self.format {
                        Some(BitFileFormat::Hex) => "HEX",
                        Some(BitFileFormat::Bytes) => "bytes",
                        _ => "0/1 text",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.format,
                            Some(BitFileFormat::Text),
                            "0/1 text",
                        );
                        ui.selectable_value(&mut self.format, Some(BitFileFormat::Hex), "HEX");
                        ui.selectable_value(&mut self.format, Some(BitFileFormat::Bytes), "bytes");
                    });
            }
            ui.separator();
            ui.label("Width");
            if ui
                .add(crate::ui_kit::NumDrag::new(&mut self.width).range(1..=65_536))
                .on_hover_text("Bits per row")
                .changed()
            {
                self.auto_width = false;
            }
            if ui
                .small_button("−")
                .on_hover_text("Width − Step (↑)")
                .clicked()
            {
                self.width = self.width.saturating_sub(self.step).max(1);
            }
            if ui
                .small_button("+")
                .on_hover_text("Width + Step (↓)")
                .clicked()
            {
                self.width += self.step;
            }
            ui.label("Step");
            ui.add(crate::ui_kit::NumDrag::new(&mut self.step).range(1..=4096))
                .on_hover_text("Width step of − / + and the ↑ / ↓ keys");
            ui.separator();
            ui.toggle_value(&mut self.show_find, "Find period…")
                .on_hover_text("Period search: candidates, score plot, Min / Max / Level");
            ui.toggle_value(&mut self.show_decode, "Decoder…").on_hover_text(
                "Asynchronous character decoder: ITA-2 (Baudot) or ASCII with start / stop bits",
            );
            if self.stream_job.is_some() || self.period_job.is_some() {
                ui.spinner();
            }
            let cands: Vec<_> = self.periods.as_ref().map_or(Vec::new(), |p| {
                p.candidates
                    .iter()
                    .filter(|c| c.multiple_of.is_none() && self.shown(c))
                    .take(4)
                    .copied()
                    .collect()
            });
            if self.periods.is_some() && cands.is_empty() && self.period_job.is_none() {
                ui.label(RichText::new("no period found").weak());
            }
            for p in cands {
                if ui
                    .small_button(format!("{}", p.period))
                    .on_hover_text(format!(
                        "{:.0} % of best, agreement {:.1} %, z {:.1}{}",
                        p.relative,
                        p.agreement,
                        p.z,
                        if p.weak() { " (weak)" } else { "" }
                    ))
                    .clicked()
                {
                    self.width = p.period;
                    self.auto_width = false;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("View");
            ui.selectable_value(&mut self.view, BitsView::Bits, "Bits");
            ui.selectable_value(&mut self.view, BitsView::Hex, "Hex");
            ui.selectable_value(&mut self.view, BitsView::Text, "Text");
            ui.label("Code");
            egui::ComboBox::from_id_salt(("bits_code", self.id))
                .width(56.0)
                .selected_text(format!("{} bit", self.code))
                .show_ui(ui, |ui| {
                    for c in bitview::CODE_GROUPS {
                        if ui
                            .selectable_label(self.code == c, format!("{c} bit"))
                            .clicked()
                        {
                            self.set_code(c);
                        }
                    }
                })
                .response
                .on_hover_text(
                    "Code group of Order, Hex and Text (5: ITA-2 letters, sent LSB first, so \
                     Reverse order is switched on; 7 / 8: ASCII)",
                );
            ui.separator();
            ui.checkbox(&mut self.invert, "Invert")
                .on_hover_text("Polarity: 0 ↔ 1");
            ui.checkbox(&mut self.reverse, "Reverse order")
                .on_hover_text("Order: reverse the bits inside each code group (first bit = LSB)");
            ui.checkbox(&mut self.differential, "Differential");
            ui.separator();
            ui.label("Slip");
            if ui
                .small_button("◀")
                .on_hover_text("Bit slip: rows start one bit earlier (←)")
                .clicked()
            {
                self.offset = self.offset.saturating_sub(1);
            }
            ui.add(
                crate::ui_kit::NumDrag::new(&mut self.offset)
                    .range(0..=self.raw.len().saturating_sub(1)),
            )
            .on_hover_text("Bits skipped at the start of the stream");
            if ui
                .small_button("▶")
                .on_hover_text("Bit slip: rows start one bit later (→)")
                .clicked()
            {
                self.offset = (self.offset + 1).min(self.raw.len().saturating_sub(1));
            }
            ui.separator();
            ui.label("Zoom X");
            ui.add(
                crate::ui_kit::NumDrag::new(&mut self.cell)
                    .range(1..=24)
                    .suffix(" px"),
            )
            .on_hover_text("Cell width");
            ui.label("Y");
            ui.add(
                crate::ui_kit::NumDrag::new(&mut self.cell_h)
                    .range(1..=24)
                    .suffix(" px"),
            )
            .on_hover_text("Row height (1 px: thin rows show the column structure)");
            ui.checkbox(&mut self.grid, "Grid");
            egui::ComboBox::from_id_salt(("bits_pal", self.id))
                .width(64.0)
                .selected_text(self.palette.name())
                .show_ui(ui, |ui| {
                    for p in BitsPalette::ALL {
                        ui.selectable_value(&mut self.palette, p, p.name());
                    }
                })
                .response
                .on_hover_text("Colours");
        });
    }

    fn sync_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Sync word");
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.pattern)
                    .id(egui::Id::unique(("bits_sync", self.id)))
                    .desired_width(200.0)
                    .hint_text("0x7E or 01111110"),
            );
            ui.label("errors ≤");
            let e = ui.add(crate::ui_kit::NumDrag::new(&mut self.errors).range(0..=64));
            let i = ui.checkbox(&mut self.inverted, "also inverted");
            if ui.button("Search").clicked()
                || (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                || e.changed()
                || i.changed()
            {
                self.search();
            }
            if self.search_job.is_some() {
                ui.spinner();
            }
            if let Some(f) = &self.found {
                let mut sp: Vec<usize> =
                    f.matches.windows(2).map(|w| w[1].pos - w[0].pos).collect();
                sp.sort_unstable();
                let med = sp.get(sp.len() / 2).copied();
                ui.label(
                    RichText::new(format!(
                        "{} matches{}",
                        f.matches.len(),
                        med.map_or(String::new(), |m| format!(", typical spacing {m} bits"))
                    ))
                    .strong(),
                );
                if let Some(m) = med
                    && ui.small_button("Use as width").clicked()
                {
                    self.width = m;
                }
            }
            if let Some(e) = &self.error {
                ui.label(RichText::new(e).color(Color32::from_rgb(255, 120, 90)));
            }
        });
    }

    /// The Find period panel (D-30a).
    fn find_panel(&mut self, ui: &mut egui::Ui) {
        let len = self
            .stream
            .as_ref()
            .map_or(self.raw.len(), |s| s.bits.len());
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Find period").strong());
                ui.label("Min");
                ui.add(
                    crate::ui_kit::NumDrag::new(&mut self.min_period)
                        .range(2..=bitview::MAX_PERIOD),
                );
                ui.label("Max");
                let mut auto = self.max_period == 0;
                if ui
                    .checkbox(&mut auto, "auto")
                    .on_hover_text("An eighth of the stream, at most 4096")
                    .changed()
                {
                    self.max_period = if auto {
                        0
                    } else {
                        bitview::default_max_period(len)
                    };
                }
                if !auto {
                    ui.add(
                        crate::ui_kit::NumDrag::new(&mut self.max_period)
                            .range(self.min_period.max(2)..=bitview::MAX_PERIOD),
                    );
                } else {
                    ui.label(RichText::new(bitview::default_max_period(len).to_string()).weak());
                }
                ui.label("Level");
                ui.add(
                    crate::ui_kit::NumDrag::new(&mut self.level)
                        .range(0.0..=100.0)
                        .speed(1.0)
                        .suffix(" %"),
                )
                .on_hover_text("List candidates with at least this % of the best one's score");
                let busy = self.period_job.is_some();
                if ui
                    .add_enabled(!busy && self.stream.is_some(), egui::Button::new("Find"))
                    .clicked()
                {
                    self.find_periods();
                }
                if let Some(h) = &self.period_job {
                    ui.add(
                        egui::ProgressBar::new(h.progress())
                            .desired_width(120.0)
                            .show_percentage(),
                    );
                    if ui.small_button("Stop").clicked() {
                        h.cancel();
                    }
                }
            });
            let Some(ps) = self.periods.take() else {
                ui.label(RichText::new("searching…").weak());
                return;
            };
            let auto_max = bitview::default_max_period(len);
            let max = if self.max_period == 0 {
                auto_max
            } else {
                self.max_period
            };
            if self.min_period.max(2) < ps.min || max.min(len / 2) > ps.max {
                ui.label(
                    RichText::new(format!(
                        "Searched {}…{}: press Find for the new range",
                        ps.min, ps.max
                    ))
                    .weak(),
                );
            }
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(230.0);
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    ui.label(RichText::new("period   of best   agreement").small().weak());
                    egui::ScrollArea::vertical()
                        .id_salt(("bits_find_list", self.id))
                        .max_height(FIND_H - 16.0)
                        .show(ui, |ui| {
                            let list: Vec<&PeriodCandidate> =
                                ps.candidates.iter().filter(|c| self.shown(c)).collect();
                            if list.is_empty() {
                                ui.label(
                                    RichText::new(format!(
                                        "no significant period in {}…{}",
                                        ps.min, ps.max
                                    ))
                                    .weak(),
                                );
                            }
                            for c in list {
                                let text = format!(
                                    "{:>6}  {:>4.0} %  {:>5.1} %{}",
                                    c.period,
                                    c.relative,
                                    c.agreement,
                                    c.multiple_of
                                        .map_or(String::new(), |q| format!("  ×{}", c.period / q))
                                );
                                let r = ui
                                    .selectable_label(
                                        self.width == c.period,
                                        RichText::new(text).monospace(),
                                    )
                                    .on_hover_text(format!(
                                        "z {:.1}, row correlation {:.2}{}{}",
                                        c.z,
                                        c.score,
                                        if c.weak() { " (weak)" } else { "" },
                                        c.multiple_of.map_or(String::new(), |q| format!(
                                            "; a multiple of {q}"
                                        ))
                                    ));
                                if r.clicked() {
                                    self.width = c.period;
                                    self.auto_width = false;
                                }
                            }
                        });
                });
                self.score_plot(ui, &ps);
            });
            self.periods = Some(ps);
        });
    }

    /// Score of every period of the range (% of best) with the level line; a click sets the
    /// width.
    fn score_plot(&mut self, ui: &mut egui::Ui, ps: &PeriodSearch) {
        let size = egui::vec2(ui.available_width().max(120.0), FIND_H);
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 2.0, Color32::from_rgb(12, 14, 24));
        let plot = rect.shrink2(egui::vec2(4.0, 12.0));
        let top = 110.0f32;
        let n = ps.z.len().max(1);
        let x_of = |per: usize| -> f32 {
            plot.left() + plot.width() * (per - ps.min) as f32 / (n.max(2) - 1) as f32
        };
        let y_of = |v: f32| plot.bottom() - plot.height() * (v.clamp(0.0, top) / top);
        let grid = Color32::from_gray(60);
        for v in [25.0, 50.0, 75.0, 100.0] {
            p.hline(plot.x_range(), y_of(v), egui::Stroke::new(0.5, grid));
        }
        // One vertical span per pixel column: the max score of the periods in it.
        let cols = plot.width().max(1.0) as usize;
        let mut pts = Vec::with_capacity(cols);
        for c in 0..cols {
            let a = ps.min + c * n / cols;
            let b = (ps.min + (c + 1) * n / cols).max(a + 1).min(ps.max + 1);
            let v = (a..b)
                .map(|q| ps.relative(q) as f32)
                .fold(f32::NEG_INFINITY, f32::max);
            if v.is_finite() {
                pts.push(egui::pos2(plot.left() + c as f32, y_of(v)));
            }
        }
        for q in &pts {
            p.line_segment(
                [egui::pos2(q.x, plot.bottom()), *q],
                egui::Stroke::new(1.0, Color32::from_rgb(90, 200, 230)),
            );
        }
        let lvl = y_of(self.level as f32);
        p.hline(
            plot.x_range(),
            lvl,
            egui::Stroke::new(1.0, Color32::from_rgb(230, 120, 60)),
        );
        let font = egui::FontId::proportional(10.0);
        p.text(
            egui::pos2(plot.right(), lvl - 1.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("Level {:.0} %", self.level),
            font.clone(),
            Color32::from_rgb(230, 120, 60),
        );
        let sig = y_of((100.0 * ps.z_limit / ps.z_best) as f32);
        p.hline(
            plot.x_range(),
            sig,
            egui::Stroke::new(0.5, Color32::from_gray(140)),
        );
        if (ps.min..=ps.max).contains(&self.width) {
            let x = x_of(self.width);
            p.vline(
                x,
                plot.y_range(),
                egui::Stroke::new(1.0, Color32::from_rgb(240, 220, 80)),
            );
        }
        p.text(
            egui::pos2(plot.left(), rect.bottom() - 1.0),
            egui::Align2::LEFT_BOTTOM,
            ps.min.to_string(),
            font.clone(),
            Color32::GRAY,
        );
        p.text(
            egui::pos2(plot.right(), rect.bottom() - 1.0),
            egui::Align2::RIGHT_BOTTOM,
            ps.max.to_string(),
            font.clone(),
            Color32::GRAY,
        );
        p.text(
            egui::pos2(plot.left(), rect.top() + 1.0),
            egui::Align2::LEFT_TOP,
            "% of best",
            font,
            Color32::GRAY,
        );
        if let Some(pos) = resp.hover_pos() {
            let f = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
            let per = ps.min + (f * (n - 1) as f32).round() as usize;
            let per = per.min(ps.max);
            crate::tooltips::readout_at_pointer(
                &resp,
                format!(
                    "period {per}: {:.0} % of best, agreement {:.1} %",
                    ps.relative(per),
                    ps.agreement[per - ps.min]
                ),
            );
            if resp.clicked() {
                // The best period within ±3 px of the click.
                let span = ((3.0 / plot.width()) * n as f32).ceil() as usize;
                let lo = per.saturating_sub(span).max(ps.min);
                let hi = (per + span).min(ps.max);
                let best = (lo..=hi)
                    .max_by(|&a, &b| ps.relative(a).total_cmp(&ps.relative(b)))
                    .unwrap_or(per);
                self.width = best;
                self.auto_width = false;
            }
        }
    }

    /// Keyboard of the raster / text views (when the pointer is over them).
    fn keys(&mut self, ui: &egui::Ui, len: usize, page: usize) {
        // Not while a text field / DragValue has the keyboard or a popup is open; only keys
        // without modifiers (⌘ / Shift / Alt + arrow are left to others).
        let ctx = ui.ctx();
        if ctx.egui_wants_keyboard_input() || egui::Popup::is_any_open(ctx) {
            return;
        }
        let total = self.total_rows(len);
        let pressed: Vec<egui::Key> = ui.input(|i| {
            i.events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } if *modifiers == egui::Modifiers::NONE => Some(*key),
                    _ => None,
                })
                .collect()
        });
        for key in pressed {
            match key {
                egui::Key::ArrowLeft => self.offset = self.offset.saturating_sub(1),
                egui::Key::ArrowRight => {
                    self.offset = (self.offset + 1).min(len.saturating_sub(1));
                }
                egui::Key::ArrowUp => {
                    self.width = self.width.saturating_sub(self.step).max(1);
                    self.auto_width = false;
                }
                egui::Key::ArrowDown => {
                    self.width += self.step;
                    self.auto_width = false;
                }
                egui::Key::PageDown => {
                    self.first_row = (self.first_row + page).min(total.saturating_sub(1));
                }
                egui::Key::PageUp => self.first_row = self.first_row.saturating_sub(page),
                egui::Key::Home => self.first_row = 0,
                egui::Key::End => self.first_row = total.saturating_sub(page),
                _ => {}
            }
        }
    }

    /// The raster of bits with the read-out line (D-30, D-30b/c).
    fn raster(&mut self, ui: &mut egui::Ui, bits: &Arc<Vec<u8>>) {
        let len = bits.len();
        let w = self.width.max(1);
        let total_rows = self.total_rows(len);
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(100.0), (avail.y - STATUS_H).max(60.0)),
            Sense::click_and_drag(),
        );
        let (cw, ch) = (self.cell.max(1) as f32, self.cell_h.max(1) as f32);
        let rows = ((rect.height() / ch) as usize).max(1);
        self.raster_rows = rows;
        let cols = ((rect.width() / cw) as usize).min(w).max(1);
        self.first_row = self.first_row.min(total_rows.saturating_sub(1));
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc != 0.0 {
                let d = (-sc / ch) as isize;
                self.first_row = (self.first_row as isize + d)
                    .clamp(0, total_rows.saturating_sub(1) as isize)
                    as usize;
            }
            self.keys(ui, len, rows);
        }
        let cell_of = |p: egui::Pos2| -> (usize, usize) {
            (
                ((p.y - rect.top()) / ch).max(0.0) as usize,
                ((p.x - rect.left()) / cw).max(0.0) as usize,
            )
        };
        let hover_bit = resp.hover_pos().and_then(|p| {
            let (r, c) = cell_of(p);
            (c < cols).then_some(())?;
            self.bit_at(len, self.first_row + r, c)
                .map(|k| (k, self.first_row + r, c))
        });
        self.hover_bit = hover_bit.map(|h| h.0);
        // Selection: drag from one bit to another; a click clears it.
        // The anchor is the bit under the press, not where egui recognises the drag (a few
        // px later; far off on a fast move).
        if resp.drag_started()
            && let Some(o) = ui.input(|i| i.pointer.press_origin())
        {
            let (r, c) = cell_of(o);
            self.sel = (c < cols)
                .then(|| self.bit_at(len, self.first_row + r, c))
                .flatten()
                .map(|k| (k, k));
        }
        if resp.dragged()
            && let (Some((a, _)), Some(p)) = (self.sel, resp.interact_pointer_pos())
        {
            let (r, c) = cell_of(p);
            let c = c.min(cols - 1);
            if let Some(k) = self.bit_at(len, self.first_row + r, c) {
                self.sel = Some((a, k));
            }
        }
        if resp.clicked() {
            self.sel = None;
        }
        let sel = self.sel.map(|(a, b)| (a.min(b), a.max(b)));
        let order = if self.reverse { self.code } else { 0 };
        let key = (
            w,
            cols,
            rows,
            self.first_row,
            self.offset,
            order,
            self.palette,
            self.stream_gen,
            self.found_gen,
        );
        let [c0, c1, bg, grid_c] = self.palette.colors();
        if self.tex_key != Some(key) {
            let mask = self
                .found
                .as_ref()
                .filter(|f| f.mask.len() == len && f.len > 0)
                .map(|f| &f.mask[..]);
            let mut px = vec![bg; cols * rows];
            for r in 0..rows {
                for c in 0..cols {
                    let Some(k) = self.bit_at(len, self.first_row + r, c) else {
                        continue;
                    };
                    let one = bits[k] == 1;
                    let col = match (mask.map_or(0, |m| m[k]), one) {
                        (1, true) => Color32::from_rgb(255, 230, 80),
                        (1, false) => Color32::from_rgb(150, 110, 0),
                        (2, true) => Color32::from_rgb(255, 120, 220),
                        (2, false) => Color32::from_rgb(120, 30, 100),
                        (_, true) => c1,
                        (_, false) => c0,
                    };
                    px[r * cols + c] = col;
                }
            }
            self.tex = Some(ui.ctx().load_texture(
                format!("bits{}", self.id),
                ColorImage::new([cols, rows], px),
                egui::TextureOptions::NEAREST,
            ));
            self.tex_key = Some(key);
        }
        let painter = ui.painter_at(rect);
        let dst =
            egui::Rect::from_min_size(rect.min, egui::vec2(cols as f32 * cw, rows as f32 * ch));
        if let Some(t) = &self.tex {
            painter.image(
                t.id(),
                dst,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        if let Some((a, b)) = sel {
            // Selection overlay: one rectangle per run of selected cells in a row.
            let tint = Color32::from_rgba_unmultiplied(60, 130, 255, 110);
            for r in 0..rows {
                let start = self.offset + (self.first_row + r) * w;
                if start > b || start + w <= a {
                    continue;
                }
                let mut run: Option<usize> = None;
                for c in 0..=cols {
                    let inside = c < cols
                        && self
                            .bit_at(len, self.first_row + r, c)
                            .is_some_and(|k| (a..=b).contains(&k));
                    match (inside, run) {
                        (true, None) => run = Some(c),
                        (false, Some(c0)) => {
                            let y = dst.top() + r as f32 * ch;
                            painter.rect_filled(
                                egui::Rect::from_min_max(
                                    egui::pos2(dst.left() + c0 as f32 * cw, y),
                                    egui::pos2(dst.left() + c as f32 * cw, y + ch),
                                ),
                                0.0,
                                tint,
                            );
                            run = None;
                        }
                        _ => {}
                    }
                }
            }
        }
        if self.grid {
            // Cell lines where cells are big enough; code group boundaries always.
            let thin = egui::Stroke::new(0.5, grid_c);
            let thick = egui::Stroke::new(1.0, grid_c.gamma_multiply(1.6));
            for c in 1..cols {
                let group = c % self.code == 0;
                if cw >= 4.0 || group && cw * self.code as f32 >= 6.0 {
                    let x = dst.left() + c as f32 * cw;
                    painter.vline(x, dst.y_range(), if group { thick } else { thin });
                }
            }
            if ch >= 4.0 {
                for r in 1..rows {
                    painter.hline(dst.x_range(), dst.top() + r as f32 * ch, thin);
                }
            }
        }
        // Read-out line (D-30b).
        let status = self.status_text(bits, hover_bit, sel);
        ui.horizontal(|ui| {
            ui.label(RichText::new(status).monospace().small());
            if let Some((a, b)) = sel
                && b > a
                && ui
                    .small_button("Width = selection")
                    .on_hover_text("Use the selected length as the row width")
                    .clicked()
            {
                self.width = b - a + 1;
                self.auto_width = false;
            }
        });
        if let Some((k, r, c)) = hover_bit {
            // A read-out, not a tooltip: shown with Help ▸ Show tooltips off too (U-36).
            crate::tooltips::readout_at_pointer(
                &resp,
                format!("bit {k} (row {r}, column {c}) = {}", bits[k]),
            );
        }
    }

    /// Text of the read-out line: bit under the pointer (index, row, column, value, the next
    /// 4 bytes in hex), selection, first row, slip.
    fn status_text(
        &self,
        bits: &[u8],
        hover: Option<(usize, usize, usize)>,
        sel: Option<(usize, usize)>,
    ) -> String {
        let mut s = match hover {
            Some((k, r, c)) => format!(
                "bit {k}  row {r}  col {c} = {}  [{}]",
                bits[k],
                bitview::hex_bytes_at(bits, k, 4, self.reverse)
            ),
            None => format!("{} bits", bits.len()),
        };
        if let Some((a, b)) = sel {
            s += &format!("   Sel {} bits ({a}…{b})", b - a + 1);
        }
        s += &format!("   first row {}", self.first_row);
        if self.offset > 0 {
            s += &format!("   slip {}", self.offset);
        }
        s
    }

    /// The Hex / Text views (D-30d): one line per row of the current width.
    fn text_view(&mut self, ui: &mut egui::Ui, bits: &Arc<Vec<u8>>) {
        let len = bits.len();
        let w = self.width.max(1);
        let total = self.total_rows(len);
        let row_h = ui.text_style_height(&egui::TextStyle::Monospace);
        let avail = ui.available_size();
        let hovered = ui.rect_contains_pointer(egui::Rect::from_min_size(
            ui.cursor().min,
            egui::vec2(avail.x, (avail.y - STATUS_H).max(40.0)),
        ));
        if hovered {
            let page = ((avail.y / row_h) as usize).max(1);
            self.keys(ui, len, page);
        }
        let (code, rev, off, hex) = (
            self.code,
            self.reverse,
            self.offset,
            self.view == BitsView::Hex,
        );
        egui::ScrollArea::both()
            .id_salt(("bits_text", self.id))
            .max_height((avail.y - STATUS_H).max(40.0))
            .auto_shrink([false, false])
            .show_rows(ui, row_h, total, |ui, range| {
                for r in range {
                    let a = (off + r * w).min(len);
                    let b = (a + w).min(len);
                    let row = &bits[a..b];
                    let body = if hex {
                        bitview::hex_row(row, code, rev)
                    } else {
                        bitview::text_row(row, code, rev)
                    };
                    ui.label(RichText::new(format!("{a:>8}  {body}")).monospace());
                }
            });
        ui.label(
            RichText::new(format!(
                "{} bits, {} rows of {w}, {code}-bit groups{}{}",
                len,
                total,
                if rev { ", reversed" } else { "" },
                if off > 0 {
                    format!(", slip {off}")
                } else {
                    String::new()
                }
            ))
            .monospace()
            .small(),
        );
    }
}

#[cfg(test)]
mod d30t_tests;
#[cfg(test)]
mod d33t_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(w: &mut BitWin) {
        // Generous: a loaded CI runner may take much longer than a desktop.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while std::time::Instant::now() < deadline {
            if w.is_settled() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("jobs did not finish");
    }

    /// The stream and the periods follow Invert / Differential (recomputed in a job), the
    /// width is taken from the first period, the search runs on the transformed stream.
    #[test]
    fn stream_periods_and_search_follow_the_toggles() {
        let sync = bitview::parse_pattern("0x5575F5").unwrap();
        let mut r = sa_gen::Rng::new(4);
        let mut bits = Vec::new();
        for _ in 0..40 {
            bits.extend_from_slice(&sync);
            bits.extend((0..176).map(|_| (r.next_u64() & 1) as u8));
        }
        let mut w = BitWin::new(1, "t", bits.clone());
        w.apply_kv("pattern", "0x5575F5");
        wait(&mut w);
        assert_eq!(w.width, 200);
        let g0 = w.stream_gen;
        assert_eq!(w.found.as_ref().unwrap().matches.len(), 40);
        // Invert: a new stream (generation), the search reruns: matches flagged inverted.
        w.invert = true;
        w.restart_stream();
        wait(&mut w);
        assert!(w.stream_gen > g0);
        let st = w.stream.as_ref().unwrap();
        assert!(st.bits.iter().zip(&bits).all(|(a, b)| a ^ b == 1));
        let f = w.found.as_ref().unwrap();
        assert_eq!(f.matches.iter().filter(|m| m.inverted).count(), 40);
        // A HEX file with 0x prefixes.
        let mut fw = BitWin::from_file(2, "f", b"0xA5 0x3C".to_vec());
        wait(&mut fw);
        assert_eq!(fw.raw.len(), 16);
    }

    /// Run the window for a few frames; the texts drawn by the last frame.
    fn frames(
        w: &mut BitWin,
        ctx: &egui::Context,
        steps: &[(f64, Vec<egui::Event>)],
    ) -> Vec<String> {
        let mut texts = Vec::new();
        for (t, events) in steps {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(900.0, 700.0),
                )),
                time: Some(*t),
                events: events.clone(),
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| w.ui(ui));
            texts.clear();
            fn walk(s: &egui::Shape, out: &mut Vec<String>) {
                match s {
                    egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
                    egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
                    _ => {}
                }
            }
            for c in &out.shapes {
                walk(&c.shape, &mut texts);
            }
            out.drop_without_applying_deltas();
        }
        texts
    }

    /// U-36 (GitHub #37): with Help ▸ Show tooltips off, hovering the bit raster still shows
    /// the read-out of the bit under the pointer, at once.
    #[test]
    fn u36_bit_readout_shows_with_tooltips_off() {
        let bits: Vec<u8> = (0..4000).map(|k| ((k * 7 / 3) & 1) as u8).collect();
        let mut w = BitWin::new(1, "t", bits);
        wait(&mut w);
        let ctx = egui::Context::default();
        crate::tooltips::set_show_tooltips(&ctx, false);
        frames(&mut w, &ctx, &[(0.0, vec![]), (0.05, vec![])]);
        // Near the left edge: the raster is only Width cells wide.
        let p = egui::pos2(14.0, 450.0);
        let texts = frames(
            &mut w,
            &ctx,
            &[(0.1, vec![egui::Event::PointerMoved(p)]), (0.13, vec![])],
        );
        assert!(
            texts
                .iter()
                .any(|t| t.starts_with("bit ") && t.contains(" = ")),
            "no bit read-out: {texts:?}"
        );
    }

    /// 7.5-bit asynchronous characters (start 0, 5 random bits, 1.5 stop bits 1) sampled
    /// once per bit.
    fn async_bits(chars: usize, seed: u64) -> Vec<u8> {
        let mut r = sa_gen::Rng::new(seed);
        let mut half = Vec::new();
        for _ in 0..chars {
            half.extend([0, 0]);
            for _ in 0..5 {
                let b = (r.next_u64() & 1) as u8;
                half.extend([b, b]);
            }
            half.extend([1, 1, 1]);
        }
        half.iter().skip(1).step_by(2).copied().collect()
    }

    /// D-30a: the Find period job on an async 7.5-bit stream sets the width to 15; Min / Max
    /// / Level rerun it; the list and the plot are drawn and a list click sets the width.
    #[test]
    fn d30a_find_period_panel() {
        let mut w = BitWin::new(1, "t", async_bits(800, 5));
        wait(&mut w);
        assert_eq!(w.width, 15);
        let ps = w.periods.as_ref().unwrap();
        assert_eq!(ps.candidates[0].period, 15);
        assert_eq!(ps.max, bitview::default_max_period(w.raw.len()));
        assert!(
            ps.candidates
                .iter()
                .any(|c| c.period == 30 && c.multiple_of == Some(15))
        );
        // A narrower range from a session: rerun.
        let mut st = w.session_state();
        st.min_period = 20;
        st.max_period = 40;
        st.show_find = true;
        w.restore_session(&st);
        wait(&mut w);
        let ps = w.periods.as_ref().unwrap();
        assert_eq!((ps.min, ps.max), (20, 40));
        assert_eq!(ps.candidates[0].period, 30, "{:?}", ps.candidates);
        let ctx = egui::Context::default();
        let texts = frames(&mut w, &ctx, &[(0.0, vec![]), (0.05, vec![])]);
        assert!(texts.iter().any(|t| t.starts_with("Level ")), "{texts:?}");
        assert!(
            texts.iter().any(|t| t.trim_start().starts_with("30 ")),
            "{texts:?}"
        );
        // Level and Min / Max filter the list at once, without a new search.
        let all = w.periods.as_ref().unwrap().candidates.len();
        w.level = 99.0;
        let zlen = w.periods.as_ref().map(|p| p.z.len());
        let shown: Vec<usize> = w
            .periods
            .as_ref()
            .unwrap()
            .candidates
            .iter()
            .filter(|c| w.shown(c))
            .map(|c| c.period)
            .collect();
        assert!(w.period_job.is_none() && w.periods.as_ref().map(|p| p.z.len()) == zlen);
        assert!(shown.len() <= all);
        assert!(
            w.periods
                .as_ref()
                .unwrap()
                .candidates
                .iter()
                .filter(|c| w.shown(c))
                .all(|c| c.relative >= 99.0)
        );
        w.level = 0.0;
        w.max_period = 29;
        assert!(
            !w.periods
                .as_ref()
                .unwrap()
                .candidates
                .iter()
                .any(|c| w.shown(c) && c.period == 30)
        );
    }

    /// D-30c: bit slip, Order and the selection map display cells to stream bits; the
    /// read-out line shows the next bytes in hex.
    #[test]
    fn d30c_slip_order_and_readout() {
        let bits = bitview::parse_pattern("0x4E64B0B0FF00").unwrap();
        let mut w = BitWin::new(1, "t", bits.clone());
        wait(&mut w);
        w.width = 16;
        assert_eq!(w.bit_at(bits.len(), 1, 3), Some(19));
        w.offset = 3;
        assert_eq!(w.bit_at(bits.len(), 0, 0), Some(3));
        assert_eq!(w.total_rows(bits.len()), 3);
        assert_eq!(w.bit_at(bits.len(), 2, 13), None, "past the end");
        w.offset = 0;
        w.reverse = true;
        w.code = 8;
        // Row 0, column 0 shows bit 7 (the last of the first byte).
        assert_eq!(w.bit_at(bits.len(), 0, 0), Some(7));
        assert_eq!(w.bit_at(bits.len(), 0, 8), Some(15));
        w.reverse = false;
        let s = w.status_text(&bits, Some((0, 0, 0)), Some((4, 11)));
        assert!(s.contains("[4E 64 B0 B0]"), "{s}");
        assert!(s.contains("Sel 8 bits (4…11)"), "{s}");
        let s = w.status_text(&bits, Some((40, 2, 8)), None);
        assert!(s.contains("[00]") && s.starts_with("bit 40 "), "{s}");
    }

    /// D-30c/d: Zoom X / Y, grid, palette, views and keyboard slip / width step in a frame.
    #[test]
    fn d30cd_views_zoom_and_keys() {
        let bits = bitview::parse_pattern(&format!("0x{}", "4869".repeat(200))).unwrap();
        let mut w = BitWin::new(1, "t", bits);
        wait(&mut w);
        w.width = 16;
        w.cell = 6;
        w.cell_h = 1;
        w.palette = BitsPalette::Amber;
        let ctx = egui::Context::default();
        let p = egui::pos2(20.0, 400.0);
        frames(
            &mut w,
            &ctx,
            &[(0.0, vec![]), (0.05, vec![egui::Event::PointerMoved(p)])],
        );
        let key = |k| egui::Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        w.step = 8;
        frames(
            &mut w,
            &ctx,
            &[(
                0.1,
                vec![key(egui::Key::ArrowRight), key(egui::Key::ArrowDown)],
            )],
        );
        assert_eq!((w.offset, w.width), (1, 24));
        frames(
            &mut w,
            &ctx,
            &[(
                0.15,
                vec![key(egui::Key::ArrowLeft), key(egui::Key::ArrowUp)],
            )],
        );
        assert_eq!((w.offset, w.width), (0, 16));
        // Modifiers: ⌘ + arrow is not a slip.
        let cmd = egui::Event::Key {
            key: egui::Key::ArrowRight,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND,
        };
        frames(&mut w, &ctx, &[(0.16, vec![cmd])]);
        assert_eq!(w.offset, 0);
        // The Sync word field has the keyboard: the arrows edit it, not the raster.
        ctx.memory_mut(|m| m.request_focus(egui::Id::unique(("bits_sync", 1u64))));
        frames(&mut w, &ctx, &[(0.17, vec![])]);
        frames(
            &mut w,
            &ctx,
            &[(
                0.18,
                vec![key(egui::Key::ArrowRight), key(egui::Key::ArrowDown)],
            )],
        );
        assert_eq!((w.offset, w.width), (0, 16), "keys reached the raster");
        ctx.memory_mut(|m| m.surrender_focus(egui::Id::unique(("bits_sync", 1u64))));
        // Code 5 (ITA-2, LSB first) switches Reverse order on, 8 off again.
        w.apply_kv("code", "5");
        assert!(w.reverse);
        w.apply_kv("code", "8");
        assert!(!w.reverse);
        // Text view: "Hi" per 16-bit row.
        w.view = BitsView::Text;
        let texts = frames(&mut w, &ctx, &[(0.2, vec![]), (0.25, vec![])]);
        assert!(texts.iter().any(|t| t.ends_with("  Hi")), "{texts:?}");
        w.view = BitsView::Hex;
        let texts = frames(&mut w, &ctx, &[(0.3, vec![]), (0.35, vec![])]);
        assert!(texts.iter().any(|t| t.ends_with("  48 69")), "{texts:?}");
    }

    /// E-5: the new settings round-trip through a session; an old session (without them)
    /// loads with the defaults.
    #[test]
    fn d30_session_round_trip_and_old_sessions() {
        let mut w = BitWin::new(1, "t", async_bits(100, 1));
        wait(&mut w);
        w.apply_kv("cell_h", "2");
        w.apply_kv("reverse", "1");
        w.apply_kv("code", "5");
        w.apply_kv("view", "text");
        w.apply_kv("offset", "3");
        w.apply_kv("palette", "ocean");
        w.apply_kv("find", "on");
        w.apply_kv("grid", "off");
        let st = w.session_state();
        let json = serde_json::to_string(&st).unwrap();
        let back: BitsState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, st);
        let mut w2 = BitWin::new(2, "t", async_bits(100, 1));
        w2.restore_session(&back);
        wait(&mut w2);
        assert_eq!(w2.session_state(), st);
        assert_eq!(
            (w2.cell_h, w2.reverse, w2.code, w2.view, w2.offset),
            (2, true, 5, BitsView::Text, 3)
        );
        assert_eq!(
            (w2.palette, w2.show_find, w2.grid),
            (BitsPalette::Ocean, true, false)
        );
        let old = r#"{"invert":false,"differential":false,"width":45,"auto_width":false,
            "cell":6,"first_row":2,"pattern":"","errors":0}"#;
        let o: BitsState = serde_json::from_str(old).unwrap();
        assert_eq!((o.cell_h, o.grid, o.code, o.step), (None, true, 8, 1));
        assert_eq!(
            (o.min_period, o.max_period, o.level),
            (2, 0, bitview::DEFAULT_LEVEL)
        );
        let mut w3 = BitWin::new(3, "t", async_bits(100, 1));
        w3.restore_session(&o);
        wait(&mut w3);
        assert_eq!((w3.cell, w3.cell_h, w3.width), (6, 6, 45));
    }
}
