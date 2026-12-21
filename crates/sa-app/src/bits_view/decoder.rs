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

impl BitWin {
    /// Start the decoding the panel needs (shown, stream ready, settings or stream changed);
    /// collect finished jobs.
    pub(super) fn poll_decode(&mut self) {
        if let Some(h) = &mut self.decode_job
            && let Some(o) = h.take_result()
        {
            self.decode_job = None;
            if let sa_jobs::JobOutcome::Done(d) = o {
                self.decoded = Some(Arc::new(Decoded::new(d)));
                self.dec_key = self.dec_job_key.take();
                self.dec_hl = None;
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
        if !self.show_decode || self.dec_key == Some(key) || self.dec_job_key == Some(key) {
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
                d.mean_stop
                    .map_or(String::new(), |s| format!("; stop measured {s:.2} bits"))
            ));
            if self.dec_key.is_some_and(|k| k.1 != self.dec_params) {
                ui.label(RichText::new("updating…").weak());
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
            ui.label(RichText::new("decoding…").weak());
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
        let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
            let job = text_job(buf.as_str(), hl, &font, normal, wrap);
            ui.fonts_mut(|f| f.layout_job(job))
        };
        let out = egui::ScrollArea::vertical()
            .id_salt(("dec_text", self.id))
            .max_height(DECODE_H)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                egui::TextEdit::multiline(&mut text)
                    .id(egui::Id::unique(("dec_edit", self.id)))
                    .desired_width(f32::INFINITY)
                    .desired_rows(4)
                    .layouter(&mut layouter)
                    .show(ui)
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
        // A click: the character under the pointer (the cursor lands on the nearest
        // boundary, left or right of it); keyboard moves: the character after the cursor.
        let cursor: Option<usize> = out.cursor_range.map(|c| c.primary.index.into());
        let clicked = if out.response.clicked()
            && let Some(p) = out.response.interact_pointer_pos()
        {
            let local = p - out.galley_pos;
            let cc = out.galley.cursor_from_pos(local);
            let x = out.galley.pos_from_cursor(cc).min.x;
            let idx: usize = cc.index.into();
            Some(if local.x < x {
                idx.saturating_sub(1)
            } else {
                idx
            })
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

/// Layout of the decoded text: the highlighted character range on a blue background, error
/// characters in orange.
fn text_job(
    s: &str,
    hl: Option<(usize, usize)>,
    font: &egui::FontId,
    normal: Color32,
    wrap: f32,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = wrap;
    let fmt = |hi: bool, err: bool| egui::TextFormat {
        font_id: font.clone(),
        color: if err {
            Color32::from_rgb(255, 140, 60)
        } else {
            normal
        },
        background: if hi {
            Color32::from_rgb(40, 90, 190)
        } else {
            Color32::TRANSPARENT
        },
        ..Default::default()
    };
    let mut seg_start = 0;
    let mut state = (false, false);
    for (ci, (b, c)) in s.char_indices().enumerate() {
        let st = (
            hl.is_some_and(|(a, z)| (a..z).contains(&ci)),
            c == ad::ERROR_CHAR,
        );
        if st != state && b > seg_start {
            job.append(&s[seg_start..b], 0.0, fmt(state.0, state.1));
            seg_start = b;
        }
        state = st;
    }
    if seg_start < s.len() || s.is_empty() {
        job.append(&s[seg_start..], 0.0, fmt(state.0, state.1));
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
        // Highlight layout: three sections around the highlighted character.
        let font = egui::FontId::monospace(12.0);
        let job = text_job("AB\u{FFFD}C", Some((1, 2)), &font, Color32::WHITE, 100.0);
        assert_eq!(job.sections.len(), 4);
        assert_eq!(job.text, "AB\u{FFFD}C");
        // Save.
        w.save_request = w.decoded_text();
        assert_eq!(w.take_save_request().as_deref(), Some(TEXT));
        assert!(w.take_save_request().is_none());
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
