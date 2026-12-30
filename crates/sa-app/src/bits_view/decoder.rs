//! The Decoder panel of the bit viewer (D-33): asynchronous ITA-2 / ASCII decoding of the
//! viewer's stream (after its Invert / Differential) with the settings, Auto, the error
//! count, the decoded text (selectable, Copy, Save…) and the link to the raster: a click in
//! the text selects the character's bits (start, data, parity, stop) and scrolls the raster
//! to them; the character under the raster pointer is highlighted in the text.
//!
//! Decoding and Auto run as cancellable background jobs (`sa_analysis::fsk::async_decode`).

use std::sync::Arc;

use eframe::egui::{self, Color32, RichText};
use sa_analysis::fsk::async_decode::{
    self as ad, AsyncCode, AsyncDecode, AsyncParams, AutoDetect, Figures, Parity, StopBits,
};

use super::BitWin;

/// Height of the decoded text area (px).
pub(super) const DECODE_H: f32 = 140.0;
/// The panel shows at most this many characters of text (Copy / Save… take all of it).
pub(super) const DISPLAY_MAX: usize = 100_000;

/// A decoding and the part of its text the panel shows.
pub(super) struct Decoded {
    pub d: AsyncDecode,
    /// Bytes / characters of `d.text` shown (at most [`DISPLAY_MAX`] characters).
    pub shown_bytes: usize,
    pub shown_chars: usize,
    /// The text is longer than the part shown.
    pub cut: bool,
}

impl Decoded {
    fn new(d: AsyncDecode) -> Decoded {
        let (shown_bytes, shown_chars, cut) = match d.text.char_indices().nth(DISPLAY_MAX) {
            Some((b, _)) => (b, DISPLAY_MAX, true),
            None => (d.text.len(), d.text.chars().count(), false),
        };
        Decoded {
            d,
            shown_bytes,
            shown_chars,
            cut,
        }
    }
}

/// Key of a decoding: stream generation and settings.
pub(super) type DecodeKey = (u64, AsyncParams);
/// Key of the laid-out text: decoding (its address), wrap width, font size, text colour,
/// pixels per point (a DPI / zoom change lays out again).
pub(super) type GalleyKey = (usize, u32, u32, Color32, u32);

impl BitWin {
    /// Start the decoding the panel needs (shown, stream ready, settings or stream changed);
    /// collect finished jobs.
    pub(super) fn poll_decode(&mut self) {
        if let Some(h) = &mut self.decode_job
            && let Some(o) = h.take_result()
        {
            self.decode_job = None;
            let key = self.dec_job_key.take();
            match o {
                sa_jobs::JobOutcome::Done(d) => {
                    self.decoded = Some(Arc::new(Decoded::new(d)));
                    self.dec_galley = None;
                    self.dec_key = key;
                    self.dec_hl = None;
                    self.dec_stopped = None;
                }
                // Stopped or failed: not restarted until Decode is pressed or the settings
                // or the stream change.
                _ => self.dec_stopped = key,
            }
        }
        if let Some(h) = &mut self.auto_job
            && let Some(o) = h.take_result()
        {
            self.auto_job = None;
            if let sa_jobs::JobOutcome::Done(r) = o {
                self.auto_note = Some(match r.best() {
                    Some(b) => {
                        self.dec_params = b.params;
                        format!("Auto: {}, {:.1} % errors", b.params.label(), b.error_rate)
                    }
                    None => "Auto: no asynchronous character found".into(),
                });
            }
        }
        let Some(st) = &self.stream else {
            return;
        };
        let key = (self.stream_gen, self.dec_params);
        if !self.show_decode
            || self.dec_key == Some(key)
            || self.dec_job_key == Some(key)
            || self.dec_stopped == Some(key)
        {
            return;
        }
        let (bits, p) = (st.bits.clone(), self.dec_params);
        self.dec_job_key = Some(key);
        self.decode_job = Some(sa_jobs::spawn("bit viewer: decode", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            ad::decode_with(&bits, &p, &prog).ok_or(sa_jobs::Cancelled)
        }));
    }

    /// Auto: rank the setups on the stream in the background; the best one is taken.
    fn start_auto(&mut self) {
        let Some(st) = &self.stream else {
            return;
        };
        let (bits, base) = (st.bits.clone(), self.dec_params);
        self.auto_note = None;
        self.auto_job = Some(sa_jobs::spawn("bit viewer: decoder auto", move |ctx| {
            let prog = crate::loader::job_progress(ctx, 1.0);
            ad::auto_detect(&bits, &base, &prog).ok_or(sa_jobs::Cancelled)
        }));
    }

    /// Select the bits of frame `i` and scroll the raster to them.
    pub(super) fn select_char(&mut self, i: usize) {
        let Some(c) = self
            .decoded
            .as_ref()
            .and_then(|d| d.d.chars.get(i).copied())
        else {
            return;
        };
        self.sel = Some((c.start, c.start + c.bits - 1));
        let w = self.width.max(1);
        if c.start >= self.offset {
            let row = (c.start - self.offset) / w;
            let rows = self.raster_rows.max(1);
            if row < self.first_row || row >= self.first_row + rows {
                self.first_row = row.saturating_sub(rows / 3);
            }
        }
    }

    /// The text to copy / save: all of it.
    pub(super) fn decoded_text(&self) -> Option<String> {
        self.decoded.as_ref().map(|d| d.d.text.clone())
    }

    /// Ask the application to save the decoded text (it owns the file dialog and refuses
    /// source files).
    pub fn take_save_request(&mut self) -> Option<String> {
        self.save_request.take()
    }

    /// The Decoder panel.
    pub(super) fn decode_panel(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| self.decode_settings(ui));
            ui.horizontal_wrapped(|ui| self.decode_status(ui));
            self.decode_text(ui);
        });
    }

    fn decode_settings(&mut self, ui: &mut egui::Ui) {
        let id = self.id;
        let p = &mut self.dec_params;
        ui.label(RichText::new("Decoder").strong());
        ui.label("Code");
        egui::ComboBox::from_id_salt(("dec_code", id))
            .width(70.0)
            .selected_text(p.code.name())
            .show_ui(ui, |ui| {
                for c in AsyncCode::ALL {
                    ui.selectable_value(&mut p.code, c, c.name());
                }
            })
            .response
            .on_hover_text("ITA-2 (Baudot, 5 bits, LTRS / FIGS) or ASCII with 7 / 8 data bits");
        ui.label("Stop");
        egui::ComboBox::from_id_salt(("dec_stop", id))
            .width(44.0)
            .selected_text(p.stop.name())
            .show_ui(ui, |ui| {
                for s in StopBits::ALL {
                    ui.selectable_value(&mut p.stop, s, s.name());
                }
            })
            .response
            .on_hover_text(
                "Stop bits. At one sample per bit 1.5 stop bits make 7- and 8-bit characters \
                 in turn; the decoder resynchronises on every start bit",
            );
        ui.add_enabled_ui(p.code != AsyncCode::Ita2, |ui| {
            ui.label("Parity");
            egui::ComboBox::from_id_salt(("dec_parity", id))
                .width(60.0)
                .selected_text(p.effective_parity().name())
                .show_ui(ui, |ui| {
                    for q in Parity::ALL {
                        ui.selectable_value(&mut p.parity, q, q.name());
                    }
                });
        });
        ui.checkbox(&mut p.invert, "Invert polarity")
            .on_hover_text("Start bit 1, stop bits 0 (after the viewer's own Invert)");
        ui.checkbox(&mut p.msb_first, "MSB first")
            .on_hover_text("Order of the data bits (default: LSB first)");
        if p.code == AsyncCode::Ita2 {
            egui::ComboBox::from_id_salt(("dec_figs", id))
                .width(64.0)
                .selected_text(p.figures.name())
                .show_ui(ui, |ui| {
                    for f in [Figures::Ita2, Figures::UsTty] {
                        ui.selectable_value(&mut p.figures, f, f.name());
                    }
                })
                .response
                .on_hover_text("Figures table");
            ui.checkbox(&mut p.unshift_on_space, "Unshift on space")
                .on_hover_text("A space in FIGS returns to LTRS");
        }
        let busy = self.auto_job.is_some();
        if ui
            .add_enabled(!busy && self.stream.is_some(), egui::Button::new("Auto"))
            .on_hover_text(
                "Try code, stop bits, parity and polarity; take the setup with the fewest \
                 framing errors",
            )
            .clicked()
        {
            self.start_auto();
        }
        if let Some(h) = &self.auto_job {
            ui.spinner();
            if ui.small_button("Stop").clicked() {
                h.cancel();
            }
        }
    }

    fn decode_status(&mut self, ui: &mut egui::Ui) {
        if let Some(h) = &self.decode_job {
            ui.add(
                egui::ProgressBar::new(h.progress())
                    .desired_width(100.0)
                    .show_percentage(),
            );
            if ui.small_button("Stop").clicked() {
                h.cancel();
            }
        }
        if let Some(d) = &self.decoded {
            let d = &d.d;
            let bad = d.error_rate() > 10.0;
            ui.label(
                RichText::new(format!(
                    "{} chars, {} errors ({:.1} %)",
                    d.chars.len(),
                    d.errors(),
                    d.error_rate()
                ))
                .strong()
                .color(if bad {
                    Color32::from_rgb(255, 140, 90)
                } else {
                    ui.visuals().strong_text_color()
                }),
            )
            .on_hover_text(format!(
                "{} framing, {} parity errors (marked {}){}",
                d.framing_errors,
                d.parity_errors,
                ad::ERROR_CHAR,
                d.mean_stop.map_or(String::new(), |s| format!(
                    "; mean gap {s:.2} bits between back-to-back characters"
                ))
            ));
            if self.dec_key != Some((self.stream_gen, self.dec_params)) {
                ui.label(
                    RichText::new(if self.decode_job.is_some() {
                        "updating…"
                    } else {
                        "out of date"
                    })
                    .weak(),
                );
            }
        }
        if self.dec_stopped.is_some() && self.decode_job.is_none() {
            ui.label(RichText::new("decoding stopped").weak());
            if ui
                .button("Decode")
                .on_hover_text("Decode with the current settings")
                .clicked()
            {
                self.dec_stopped = None;
            }
        }
        if let Some(n) = &self.auto_note {
            ui.label(RichText::new(n).weak());
        }
        let has = self.decoded.is_some();
        if ui
            .add_enabled(has, egui::Button::new("Copy"))
            .on_hover_text("Copy all the decoded text")
            .clicked()
            && let Some(t) = self.decoded_text()
        {
            ui.ctx().copy_text(t);
        }
        if ui
            .add_enabled(has, egui::Button::new("Save…"))
            .on_hover_text("Save the decoded text as .txt")
            .clicked()
        {
            self.save_request = self.decoded_text();
        }
    }

    fn decode_text(&mut self, ui: &mut egui::Ui) {
        let Some(dec) = self.decoded.clone() else {
            let msg = if self.dec_stopped.is_some() {
                "not decoded"
            } else {
                "decoding…"
            };
            ui.label(RichText::new(msg).weak());
            return;
        };
        // The character under the raster pointer.
        if let Some(k) = self.hover_bit {
            self.dec_hl = dec.d.char_at_bit(k);
        }
        let hl = self
            .dec_hl
            .and_then(|i| dec.d.chars.get(i))
            .filter(|c| c.text_len > 0 && c.text_start < dec.shown_chars)
            .map(|c| (c.text_start, c.text_start + c.text_len));
        let mut text: &str = &dec.d.text[..dec.shown_bytes];
        let font = egui::TextStyle::Monospace.resolve(ui.style());
        let normal = ui.visuals().text_color();
        // The galley is laid out once per decoding / width / style (up to DISPLAY_MAX
        // characters); the highlight is painted over it.
        let cache = &mut self.dec_galley;
        let dec_ptr = Arc::as_ptr(&dec) as usize;
        let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
            let key = (
                dec_ptr,
                wrap.to_bits(),
                font.size.to_bits(),
                normal,
                ui.ctx().pixels_per_point().to_bits(),
            );
            if let Some((k, g)) = cache.as_ref()
                && *k == key
            {
                return g.clone();
            }
            let g = ui.fonts_mut(|f| f.layout_job(text_job(buf.as_str(), &font, normal, wrap)));
            *cache = Some((key, g.clone()));
            g
        };
        let out = egui::ScrollArea::vertical()
            .id_salt(("dec_text", self.id))
            .max_height(DECODE_H)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                let out = egui::TextEdit::multiline(&mut text)
                    .id(egui::Id::unique(("dec_edit", self.id)))
                    .desired_width(f32::INFINITY)
                    .desired_rows(4)
                    .layouter(&mut layouter)
                    .show(ui);
                if let Some((a, z)) = hl {
                    let tint = Color32::from_rgba_unmultiplied(60, 130, 255, 110);
                    for r in char_rects(&out.galley, a, z) {
                        ui.painter()
                            .rect_filled(r.translate(out.galley_pos.to_vec2()), 0.0, tint);
                    }
                }
                out
            })
            .inner;
        if dec.cut {
            ui.label(
                RichText::new(format!(
                    "showing the first {DISPLAY_MAX} characters; Copy / Save… take all"
                ))
                .weak()
                .small(),
            );
        }
        // A click: the character under the pointer; keyboard moves: the character after the
        // cursor.
        let cursor: Option<usize> = out.cursor_range.map(|c| c.primary.index.into());
        let clicked = if out.response.clicked()
            && let Some(p) = out.response.interact_pointer_pos()
        {
            Some(char_under(&out.galley, p - out.galley_pos))
        } else {
            None
        };
        let moved = cursor != self.dec_cursor && out.response.has_focus();
        self.dec_cursor = cursor;
        if let Some(ci) = clicked.or(if moved { cursor } else { None })
            && let Some(i) = dec.d.char_at_text(ci)
        {
            self.dec_hl = Some(i);
            self.select_char(i);
        }
    }
}

/// Character of `galley` under the point `local` (relative to the galley's origin). The
/// cursor of a point lands on the nearest character boundary: when the point is left of it
/// (or the boundary is the start of the next wrapped row) the character is the one before.
pub(super) fn char_under(galley: &egui::Galley, local: egui::Vec2) -> usize {
    let cc = galley.cursor_from_pos(local);
    let r = galley.pos_from_cursor(cc);
    let idx: usize = cc.index.into();
    if local.x < r.min.x || local.y < r.min.y {
        idx.saturating_sub(1)
    } else {
        idx
    }
}

/// Rectangles (galley coordinates) of characters `a..z` of `galley`.
pub(super) fn char_rects(galley: &egui::Galley, a: usize, z: usize) -> Vec<egui::Rect> {
    let n: usize = galley.text().chars().count();
    let glyph_w = galley
        .rows
        .iter()
        .flat_map(|r| r.row.glyphs.first())
        .map(|g| g.advance_width)
        .next()
        .unwrap_or(8.0);
    (a..z.min(n))
        .map(|ci| {
            // A character at a wrapped row break starts the next row.
            let r0 = galley.pos_from_cursor(egui::text::CCursor {
                index: ci.into(),
                prefer_next_row: true,
            });
            let r1 = galley.pos_from_cursor(egui::text::CCursor::new(ci + 1));
            // The next character on the same row gives the right edge; at a row end, a
            // glyph's advance (monospace: all the same).
            let x1 = if (r1.min.y - r0.min.y).abs() < 0.5 && r1.min.x > r0.min.x {
                r1.min.x
            } else {
                r0.min.x + glyph_w
            };
            egui::Rect::from_min_max(r0.min, egui::pos2(x1, r0.max.y))
        })
        .collect()
}

/// Layout of the decoded text: error characters in orange.
fn text_job(s: &str, font: &egui::FontId, normal: Color32, wrap: f32) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = wrap;
    let fmt = |err: bool| egui::TextFormat {
        font_id: font.clone(),
        color: if err {
            Color32::from_rgb(255, 140, 60)
        } else {
            normal
        },
        ..Default::default()
    };
    let mut seg_start = 0;
    let mut state = false;
    for (b, c) in s.char_indices() {
        let err = c == ad::ERROR_CHAR;
        if err != state && b > seg_start {
            job.append(&s[seg_start..b], 0.0, fmt(state));
            seg_start = b;
        }
        state = err;
    }
    if seg_start < s.len() || s.is_empty() {
        job.append(&s[seg_start..], 0.0, fmt(state));
    }
    job
}

/// Job of Auto.
pub(super) type AutoJob = sa_jobs::JobHandle<AutoDetect>;

#[cfg(test)]
mod tests {
    use super::super::BitsState;
    use super::*;

    fn wait(w: &mut BitWin) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while std::time::Instant::now() < deadline {
            if w.is_settled() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("jobs did not finish");
    }

    const TEXT: &str = "CQ CQ DE TEST 599 73\nRYRYRY 12345\n";

    fn ita2_stream() -> Vec<u8> {
        ad::encode(&ad::ita2_encode(TEXT), &AsyncParams::default(), &[0, 0, 3])
    }

    fn run(w: &mut BitWin, ctx: &egui::Context, t: f64, events: Vec<egui::Event>) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 700.0),
            )),
            time: Some(t),
            events,
            ..Default::default()
        };
        let out = ctx.run_ui(input, |ui| w.ui(ui));
        out.drop_without_applying_deltas();
    }

    /// D-33: the panel decodes in a job, re-decodes on a settings change, and Auto finds the
    /// setup of an inverted stream.
    #[test]
    fn d33_decoder_panel_decodes_and_auto() {
        let mut w = BitWin::new(1, "t", ita2_stream());
        w.apply_kv("decode", "on");
        wait(&mut w);
        let d = &w.decoded.as_ref().unwrap().d;
        assert_eq!(d.text, TEXT);
        assert_eq!(d.errors(), 0);
        // Wrong code: errors counted, text re-decoded.
        w.dec_params.code = AsyncCode::Ascii8;
        wait(&mut w);
        assert!(w.decoded.as_ref().unwrap().d.error_rate() > 10.0);
        // The viewer's Invert makes the stream inverted; Auto finds the polarity.
        w.dec_params.code = AsyncCode::Ita2;
        w.invert = true;
        w.restart_stream();
        wait(&mut w);
        w.start_auto();
        wait(&mut w);
        assert!(w.dec_params.invert, "{:?}", w.auto_note);
        assert_eq!(w.dec_params.stop, StopBits::OneHalf);
        assert!(
            w.auto_note
                .as_ref()
                .unwrap()
                .contains("ITA-2 5N1.5 inverted")
        );
        let d = &w.decoded.as_ref().unwrap().d;
        assert_eq!(d.text, TEXT);
        // Frames render: the status line and the text.
        let ctx = egui::Context::default();
        run(&mut w, &ctx, 0.0, vec![]);
        run(&mut w, &ctx, 0.05, vec![]);
    }

    /// D-33: a character selects its bits and scrolls the raster; the raster pointer
    /// highlights the character; the save request carries all the text.
    #[test]
    fn d33_text_bits_link_and_save() {
        let mut w = BitWin::new(1, "t", ita2_stream());
        w.apply_kv("decode", "on");
        wait(&mut w);
        w.width = 15;
        w.raster_rows = 4;
        let d = w.decoded.as_ref().unwrap().d.clone();
        let i = d.chars.len() - 3;
        w.select_char(i);
        let c = d.chars[i];
        assert_eq!(w.sel, Some((c.start, c.start + c.bits - 1)));
        let row = c.start / 15;
        assert!((w.first_row..w.first_row + 4).contains(&row));
        // The raster pointer over a bit of character 5.
        let ctx = egui::Context::default();
        w.hover_bit = Some(d.chars[5].start + 2);
        run(&mut w, &ctx, 0.0, vec![]);
        // The raster draws after the panel and clears the hover when the pointer is away.
        assert_eq!(w.dec_hl, Some(5));
        // Layout: the error character in its own section.
        let font = egui::FontId::monospace(12.0);
        let job = text_job("AB\u{FFFD}C", &font, Color32::WHITE, 100.0);
        assert_eq!(job.sections.len(), 3);
        assert_eq!(job.text, "AB\u{FFFD}C");
        // Save.
        w.save_request = w.decoded_text();
        assert_eq!(w.take_save_request().as_deref(), Some(TEXT));
        assert!(w.take_save_request().is_none());
    }

    /// D-33: a click maps to the glyph under the pointer (left and right halves, a
    /// multi-character `<BEL>`, a wrapped row); the highlight rectangles cover the glyphs.
    #[test]
    fn d33_click_maps_to_the_character_under_the_pointer() {
        let ctx = egui::Context::default();
        ctx.run_ui(egui::RawInput::default(), |_| {})
            .drop_without_applying_deltas();
        let font = egui::FontId::monospace(14.0);
        let lay = |s: &str, wrap: f32| {
            ctx.fonts_mut(|f| f.layout_job(text_job(s, &font, Color32::WHITE, wrap)))
        };
        let cur = |g: &egui::Galley, i: usize| g.pos_from_cursor(egui::text::CCursor::new(i));
        let g = lay("AB<BEL>C", f32::INFINITY);
        // Glyph advance (positions are snapped to pixels: measure over the row).
        let w = cur(&g, 8).min.x / 8.0;
        assert!(w > 1.0);
        let y = cur(&g, 0).center().y;
        let at = |x: f32, y: f32| egui::vec2(x, y);
        let mid = |g: &egui::Galley, i: usize, f: f32| cur(g, i).min.x + f * w;
        assert_eq!(char_under(&g, at(mid(&g, 0, 0.25), y)), 0);
        assert_eq!(char_under(&g, at(mid(&g, 0, 0.75), y)), 0);
        assert_eq!(char_under(&g, at(mid(&g, 1, 0.25), y)), 1);
        assert_eq!(char_under(&g, at(mid(&g, 1, 0.9), y)), 1);
        assert_eq!(char_under(&g, at(mid(&g, 4, 0.6), y)), 4);
        assert_eq!(char_under(&g, at(mid(&g, 7, 0.5), y)), 7);
        // Inside <BEL>: its frame.
        let p = AsyncParams::default();
        let bits = ad::encode(&[1, 3, 27, 11, 31, 25], &p, &[]);
        let d = ad::decode(&bits, &p);
        assert_eq!(d.text, "EA<BEL>B");
        let i = d
            .char_at_text(char_under(&g, at(mid(&g, 4, 0.6), y)))
            .unwrap();
        assert_eq!(d.chars[i].value, 11);
        // Wrapped rows: `b` = the first character of the second row (its cursor without
        // prefer-next-row sits at the end of the first row).
        let g = lay("ABCDEFGHIJ", 4.5 * w);
        let y0 = cur(&g, 1).center().y;
        let b = (1..10)
            .find(|&i| cur(&g, i + 1).center().y > y0 + 1.0)
            .expect("not wrapped");
        let y1 = cur(&g, b + 1).center().y;
        assert_eq!(
            char_under(&g, at(mid(&g, b - 1, 0.75), y0)),
            b - 1,
            "right half of the row's last"
        );
        assert_eq!(char_under(&g, at(0.1 * w, y1)), b);
        assert_eq!(char_under(&g, at(1.5 * w, y1)), b + 1);
        // Highlight rectangles: one per glyph, on its row.
        let r = char_rects(&g, b - 1, b + 2);
        assert_eq!(r.len(), 3);
        assert!(
            (r[0].min.x - cur(&g, b - 1).min.x).abs() < 0.5 && (r[0].width() - w).abs() < 1.0,
            "{r:?}, w {w}"
        );
        assert!(r[1].min.x.abs() < 1.0 && r[1].min.y > r[0].min.y, "{r:?}");
        assert!((r[2].min.x - w).abs() < 1.0, "{r:?}");
    }

    /// D-33: a stopped decoding is not restarted by itself; Decode (clearing the stop) or a
    /// new setting runs it again.
    #[test]
    fn d33_stopped_decoding_stays_stopped() {
        let mut w = BitWin::new(1, "t", ita2_stream());
        wait(&mut w);
        w.show_decode = true;
        let key = (w.stream_gen, w.dec_params);
        w.dec_stopped = Some(key);
        wait(&mut w);
        assert!(w.decoded.is_none() && w.decode_job.is_none());
        w.dec_stopped = None;
        wait(&mut w);
        assert_eq!(w.decoded.as_ref().unwrap().d.text, TEXT);
        // A cancelled job records its key and is not restarted. The job runs until it is
        // cancelled, so the check never depends on timing.
        w.dec_params.stop = StopBits::Two;
        let key = (w.stream_gen, w.dec_params);
        w.dec_job_key = Some(key);
        w.decode_job = Some(sa_jobs::spawn("test: decode until stopped", |ctx| {
            loop {
                ctx.check()?;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }));
        w.poll();
        assert!(w.decode_job.is_some());
        w.decode_job.as_ref().unwrap().cancel();
        wait(&mut w);
        assert_eq!(w.dec_stopped, Some(key));
        assert!(w.decode_job.is_none());
        assert_ne!(
            w.dec_key,
            Some(key),
            "not decoded with the stopped settings"
        );
        // Decode runs it.
        w.dec_stopped = None;
        wait(&mut w);
        assert_eq!(w.dec_key, Some(key));
    }

    /// E-5: the decoder settings round-trip through a session; old sessions get the
    /// defaults.
    #[test]
    fn d33_session_round_trip() {
        let mut w = BitWin::new(1, "t", ita2_stream());
        w.apply_kv("decode", "on");
        w.apply_kv("decode_code", "ascii7");
        w.apply_kv("decode_stop", "2");
        w.dec_params.parity = Parity::Odd;
        wait(&mut w);
        let st = w.session_state();
        let back: BitsState = serde_json::from_str(&serde_json::to_string(&st).unwrap()).unwrap();
        assert_eq!(back, st);
        assert!(back.show_decode);
        assert_eq!(back.decoder.code, AsyncCode::Ascii7);
        assert_eq!(back.decoder.stop, StopBits::Two);
        let mut w2 = BitWin::new(2, "t", ita2_stream());
        w2.restore_session(&back);
        wait(&mut w2);
        assert_eq!(w2.session_state(), st);
        assert!(w2.decoded.is_some());
        let old = r#"{"invert":false,"differential":false,"width":45,"auto_width":false,
            "cell":6,"first_row":2,"pattern":"","errors":0}"#;
        let o: BitsState = serde_json::from_str(old).unwrap();
        assert!(!o.show_decode);
        assert_eq!(o.decoder, AsyncParams::default());
        // A partial decoder object (a later field missing) loads too.
        let o: AsyncParams = serde_json::from_str(r#"{"code":"Ascii8"}"#).unwrap();
        assert_eq!((o.code, o.stop), (AsyncCode::Ascii8, StopBits::OneHalf));
    }
}
