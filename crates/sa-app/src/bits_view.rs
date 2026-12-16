//! Bit stream viewer (D-30): raster of the bits with an adjustable row width (bits per row),
//! suggested widths from the autocorrelation, sync word search with tolerance (matches
//! highlighted), invert / differential. Bits come from PhasePlane, the FSK-2 / MFSK
//! demodulators or a file (File → Open bit stream…, format guessed or chosen).
//!
//! Nothing heavy runs on the UI thread: the transformed stream (invert / differential), the
//! period search (FFT autocorrelation) and the sync word search with its highlight mask are
//! computed in cancellable background jobs and cached; the raster texture is rebuilt only for
//! the visible cells when the view changes.

use std::sync::Arc;

use eframe::egui::{self, Color32, ColorImage, RichText, Sense, TextureHandle};
use sa_analysis::fsk::bitview::{self, BitFileFormat, Match, PeriodCandidate};
use sa_jobs::{JobHandle, JobOutcome};

/// Raster texture key: width, columns, rows, first row, cell, stream generation, search
/// generation.
type TexKey = (usize, usize, usize, usize, u32, u64, u64);

/// Transformed stream with its suggested periods.
struct Stream {
    bits: Arc<Vec<u8>>,
    periods: Vec<PeriodCandidate>,
}

/// Sync word search result: matches, pattern length and the highlight mask (0 / 1 / 2).
struct Found {
    matches: Vec<Match>,
    len: usize,
    mask: Vec<u8>,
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
    cell: u32,
    first_row: usize,
    pattern: String,
    errors: usize,
    inverted: bool,
    stream: Option<Stream>,
    stream_gen: u64,
    stream_job: Option<JobHandle<Stream>>,
    found: Option<Found>,
    found_gen: u64,
    search_job: Option<JobHandle<Result<Found, String>>>,
    /// Search requested while the stream was still being prepared.
    search_pending: bool,
    error: Option<String>,
    tex: Option<TextureHandle>,
    tex_key: Option<TexKey>,
}

impl std::fmt::Debug for BitWin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BitWin")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Session state of a bit viewer ([`BitWin::session_state`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BitsState {
    pub invert: bool,
    pub differential: bool,
    pub width: usize,
    pub auto_width: bool,
    pub cell: u32,
    pub first_row: usize,
    pub pattern: String,
    pub errors: usize,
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
            first_row: 0,
            pattern: String::new(),
            errors: 0,
            inverted: true,
            stream: None,
            stream_gen: 0,
            stream_job: None,
            found: None,
            found_gen: 0,
            search_job: None,
            search_pending: false,
            error: None,
            tex: None,
            tex_key: None,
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
        }
    }

    /// Restore [`BitWin::session_state`].
    pub fn restore_session(&mut self, st: &BitsState) {
        let restream = st.invert != self.invert || st.differential != self.differential;
        self.invert = st.invert;
        self.differential = st.differential;
        self.width = st.width.max(1);
        self.auto_width = st.auto_width;
        self.cell = st.cell.max(1);
        self.first_row = st.first_row;
        self.pattern = st.pattern.clone();
        self.errors = st.errors;
        if restream {
            self.restart_stream();
        } else {
            self.search();
        }
        self.tex_key = None;
    }

    /// No job running (screenshot mode).
    pub fn is_settled(&mut self) -> bool {
        self.poll();
        self.stream_job.is_none() && self.search_job.is_none() && !self.search_pending
    }

    /// Screenshot mode settings (`width`, `pattern`, `errors`, `cell`).
    pub fn apply_kv(&mut self, k: &str, v: &str) {
        match k {
            "width" => {
                self.width = v.parse().unwrap_or(self.width);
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
            "cell" => self.cell = v.parse().unwrap_or(4),
            _ => eprintln!("unknown bit viewer key '{k}'"),
        }
    }

    /// Transform and period search in the background (after Invert / Differential / a new
    /// format).
    fn restart_stream(&mut self) {
        let (raw, inv, diff) = (self.raw.clone(), self.invert, self.differential);
        self.stream_job = Some(sa_jobs::spawn("bit viewer: periods", move |ctx| {
            let bits = bitview::transform(&raw, inv, diff);
            ctx.check()?;
            let prog = crate::loader::job_progress(ctx, 1.0);
            let periods = bitview::find_periods_with(&bits, bitview::MAX_PERIOD, 6, &prog)
                .ok_or(sa_jobs::Cancelled)?;
            Ok(Stream {
                bits: Arc::new(bits),
                periods,
            })
        }));
        self.search_pending = !self.pattern.trim().is_empty();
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
                if self.auto_width
                    && let Some(p) = st.periods.first()
                {
                    self.width = p.period;
                }
                self.auto_width = false;
                self.stream = Some(st);
                self.stream_gen += 1;
                if self.search_pending {
                    self.search();
                }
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
    }

    /// Draw the window.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.poll();
        let before = (self.invert, self.differential, self.format);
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
                .add(egui::DragValue::new(&mut self.width).range(1..=65_536))
                .on_hover_text("Bits per row")
                .changed()
            {
                self.auto_width = false;
            }
            if ui.small_button("−").clicked() {
                self.width = self.width.saturating_sub(1).max(1);
            }
            if ui.small_button("+").clicked() {
                self.width += 1;
            }
            ui.label("Suggested:");
            if self.stream_job.is_some() {
                ui.spinner();
            }
            let periods: Vec<PeriodCandidate> = self
                .stream
                .as_ref()
                .map_or(Vec::new(), |s| s.periods.clone());
            if periods.is_empty() && self.stream_job.is_none() {
                ui.label(RichText::new("no period found").weak());
            }
            for p in periods {
                if ui
                    .small_button(format!("{}", p.period))
                    .on_hover_text(format!("autocorrelation {:.3}", p.score))
                    .clicked()
                {
                    self.width = p.period;
                }
            }
            ui.separator();
            ui.checkbox(&mut self.invert, "Invert");
            ui.checkbox(&mut self.differential, "Differential");
            ui.label("cell");
            ui.add(
                egui::DragValue::new(&mut self.cell)
                    .range(1..=12)
                    .suffix(" px"),
            );
        });
        if before != (self.invert, self.differential, self.format) {
            if before.2 != self.format
                && let (Some(f), Some(fmt)) = (&self.file, self.format)
            {
                self.raw = Arc::new(bitview::parse_bits(f, fmt));
            }
            self.restart_stream();
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Sync word");
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.pattern)
                    .desired_width(200.0)
                    .hint_text("0x7E or 01111110"),
            );
            ui.label("errors ≤");
            let e = ui.add(egui::DragValue::new(&mut self.errors).range(0..=64));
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
        let Some(st) = &self.stream else {
            ui.label(RichText::new("preparing the stream…").weak());
            return;
        };
        let bits = st.bits.clone();
        let w = self.width.max(1);
        let total_rows = bits.len().div_ceil(w);
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(100.0), avail.y.max(80.0)),
            Sense::hover(),
        );
        let cell = self.cell.max(1) as f32;
        let rows = ((rect.height() / cell) as usize).max(1);
        let cols = ((rect.width() / cell) as usize).min(w).max(1);
        if resp.hovered() {
            let sc = ui.input(|i| i.smooth_scroll_delta.y);
            if sc != 0.0 {
                let d = (-sc / cell) as isize;
                self.first_row = (self.first_row as isize + d)
                    .clamp(0, total_rows.saturating_sub(1) as isize)
                    as usize;
            }
        }
        let key = (
            w,
            cols,
            rows,
            self.first_row,
            self.cell,
            self.stream_gen,
            self.found_gen,
        );
        if self.tex_key != Some(key) {
            let mask = self
                .found
                .as_ref()
                .filter(|f| f.mask.len() == bits.len() && f.len > 0)
                .map(|f| &f.mask[..]);
            let mut px = vec![Color32::from_rgb(10, 10, 30); cols * rows];
            for r in 0..rows {
                for c in 0..cols {
                    let k = (self.first_row + r) * w + c;
                    if k >= bits.len() {
                        continue;
                    }
                    let one = bits[k] == 1;
                    px[r * cols + c] = match (mask.map_or(0, |m| m[k]), one) {
                        (1, true) => Color32::from_rgb(255, 230, 80),
                        (1, false) => Color32::from_rgb(150, 110, 0),
                        (2, true) => Color32::from_rgb(255, 120, 220),
                        (2, false) => Color32::from_rgb(120, 30, 100),
                        (_, true) => Color32::from_gray(230),
                        (_, false) => Color32::from_gray(40),
                    };
                }
            }
            self.tex = Some(ui.ctx().load_texture(
                format!("bits{}", self.id),
                ColorImage::new([cols, rows], px),
                egui::TextureOptions::NEAREST,
            ));
            self.tex_key = Some(key);
        }
        if let Some(t) = &self.tex {
            let dst = egui::Rect::from_min_size(
                rect.min,
                egui::vec2(cols as f32 * cell, rows as f32 * cell),
            );
            ui.painter_at(rect).image(
                t.id(),
                dst,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        if let Some(p) = resp.hover_pos() {
            let c = ((p.x - rect.left()) / cell) as usize;
            let r = ((p.y - rect.top()) / cell) as usize;
            let k = (self.first_row + r) * w + c;
            if c < cols && k < bits.len() {
                // A read-out, not a tooltip: shown with Help ▸ Show tooltips off too (U-36).
                crate::tooltips::readout_at_pointer(
                    &resp,
                    format!(
                        "bit {k} (row {}, column {c}) = {}",
                        self.first_row + r,
                        bits[k]
                    ),
                );
            }
        }
    }
}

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

    /// U-36 (GitHub #37): with Help ▸ Show tooltips off, hovering the bit raster still shows
    /// the read-out of the bit under the pointer, at once.
    #[test]
    fn u36_bit_readout_shows_with_tooltips_off() {
        let bits: Vec<u8> = (0..4000).map(|k| ((k * 7 / 3) & 1) as u8).collect();
        let mut w = BitWin::new(1, "t", bits);
        wait(&mut w);
        let ctx = egui::Context::default();
        crate::tooltips::set_show_tooltips(&ctx, false);
        let mut run = |t: f64, events: Vec<egui::Event>| -> Vec<String> {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 600.0),
                )),
                time: Some(t),
                events,
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| w.ui(ui));
            let mut texts = Vec::new();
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
            texts
        };
        run(0.0, Vec::new());
        run(0.05, Vec::new());
        // Near the left edge: the raster is only Width cells wide.
        let p = egui::pos2(14.0, 450.0);
        run(0.1, vec![egui::Event::PointerMoved(p)]);
        let texts = run(0.13, Vec::new());
        assert!(
            texts
                .iter()
                .any(|t| t.starts_with("bit ") && t.contains(" = ")),
            "no bit read-out: {texts:?}"
        );
    }
}
