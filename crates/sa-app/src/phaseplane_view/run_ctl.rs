//! Run control and segment quality of the PhasePlane window (P-40…P-44, GitHub #25 stage 2).
//!
//! * **Speed** (P-40): the slider under `Contrast` sets how fast a `Start` run with `Life`
//!   advances, in symbols per second (1 … 10⁶, logarithmic: slow motion at the left); its
//!   right end (`max`) shows the whole run at once. The `Delay` slider stays the sampling
//!   instant within the symbol (clock phase, `timing_offset`).
//! * **Pause / Resume** (P-41): holds the playback of a run where it is — the constellation,
//!   the tracked Carrier / BR in the fields (the loops' state at that symbol, recorded by the
//!   demodulator) and the position stay; `Resume` goes on from there. The position of a run
//!   is shown on the progress bar (seconds), as a tick on the upper graph's time bar and as a
//!   dashed line on the document's sonogram.
//! * **Mark segment** (P-42): sets the document's V markers to the samples of the symbols
//!   shown ([`DemodResult::segment_of`](sa_analysis::phaseplane::DemodResult::segment_of)),
//!   an Undo step like any marker change.
//! * **Run segment** (P-43): `Start` again, the demodulation restricted to the document's V
//!   markers; `Whole` returns to the window's selection.
//! * **Quality strip** (P-44): the relative S/N of every block along the window's selection
//!   ([`sa_analysis::pp_quality`], a background job with the current settings, `Quality`).
//!   Hover: the block's time and value; drag over blocks: the V markers are set to them,
//!   double-click on a block: to that block; `Best`: to the longest good run.
//! * **Strip ↔ upper graph** (P-45): the strip frames the time span of the upper graph's
//!   window (`Blocks` × 512 samples where the time bar put it, P-37); a click on the strip
//!   moves that window there (centred on the click, clamped to the range), which re-computes
//!   the upper graph as the time bar does and moves the bar's handle.
//!
//! With the ISD corrector on (Corr-ON) the demodulation runs on the corrected signal of the
//! run's part (the selection or the segment), which lasts as long as that part: its symbols
//! map to the record, so the position, `Mark segment` and `Run segment` work as without it
//! (P-55); the quality curve is then of the corrected signal too.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use sa_analysis::pp_quality::{QualityBlock, QualityCurve, QualityParams};
use sa_core::Selection;

use super::{CYAN, GREEN, PhasePlaneWin, PpAction, RED, YELLOW};

/// Slowest run speed, symbols per second.
pub const SPEED_MIN: f64 = 1.0;
/// Run speed of the slider's right end: the whole run at once (as fast as possible).
pub const SPEED_MAX: f64 = 1.0e6;
/// Height of the quality strip.
pub const QSTRIP_H: f32 = 40.0;
/// Colour of the upper graph's window on the quality strip (P-45).
pub const WINDOW_FRAME: Color32 = Color32::from_rgb(140, 200, 255);
/// `Best`: blocks within this much of the typical level of the best part
/// ([`sa_analysis::pp_quality::QualityCurve::best_run`]).
pub const BEST_DROP_DB: f64 = 3.0;

/// The speed is the slider's right end (or not finite): the whole run at once.
pub fn is_max_speed(speed: f64) -> bool {
    !speed.is_finite() || speed >= SPEED_MAX
}

/// Symbols a playback at `speed` symbols/s advances in `dt` s; at [`SPEED_MAX`] (or a
/// non-finite speed) past the end of a run of `n` symbols, i.e. the whole run at once.
pub fn run_step(speed: f64, dt: f64, n: usize) -> f64 {
    if is_max_speed(speed) {
        return n as f64 + 1.0;
    }
    let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
    speed.max(0.0) * dt
}

/// Colour of a block: green with carrier lock, yellow 3 dB over the noise baseline, red
/// below, grey at the floor (no constellation).
fn block_color(b: &QualityBlock, baseline_db: f64) -> Color32 {
    if b.floor {
        Color32::from_gray(80)
    } else if b.carrier_locked {
        GREEN
    } else if b.db >= baseline_db + 3.0 {
        YELLOW
    } else {
        RED
    }
}

impl PhasePlaneWin {
    // ------------------------------------------------------------- P-40, P-41

    /// The run-speed slider (P-40).
    pub(super) fn speed_slider(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let mut v = self.speed.clamp(SPEED_MIN, SPEED_MAX);
            if ui
                .add(
                    egui::Slider::new(&mut v, SPEED_MIN..=SPEED_MAX)
                        .logarithmic(true)
                        .show_value(false),
                )
                .on_hover_text(
                    "Run speed (slow motion of the run): symbols per second of a Start run \
                     with Life; the right end shows the whole run at once",
                )
                .changed()
            {
                self.speed = v;
            }
            ui.label(if self.speed >= SPEED_MAX {
                "Speed max".to_string()
            } else if self.speed < 10.0 {
                format!("Speed {:.1} sym/s", self.speed)
            } else {
                format!("Speed {:.0} sym/s", self.speed)
            });
        });
    }

    /// `Pause` / `Resume` (P-41).
    pub(super) fn pause_button(&mut self, ui: &mut egui::Ui, size: Vec2) {
        let label = if self.paused { "Resume" } else { "Pause" };
        if ui
            .add_enabled(self.playing, egui::Button::new(label).min_size(size))
            .on_hover_text(
                "Pause the run: the constellation, the tracked Carrier / BR and the position \
                 stay; Resume goes on from there (P-41)",
            )
            .on_disabled_hover_text("Pauses a Start run with Life on")
            .clicked()
        {
            self.press_pause();
        }
    }

    /// `Pause` / `Resume` of a running playback; `false` when no run plays.
    pub fn press_pause(&mut self) -> bool {
        if !self.playing {
            return false;
        }
        self.paused = !self.paused;
        true
    }

    /// Record sample of the current position of a run (`None` when no run plays, the sample
    /// rate is not known or the plane shows the corrector's training symbols). Under Corr-ON
    /// the corrected signal's symbols map to the record too: it covers the run's part and
    /// lasts as long (P-33, P-55).
    pub fn play_position(&self) -> Option<usize> {
        // Also not while the shown result is not the run's (waiting for the run `Start` asked
        // for, or of another segment): its symbol 0 is elsewhere in the record.
        if !self.playing
            || self.isd_view()
            || self.sample_rate <= 0.0
            || (self.computing && self.restart_on_result)
            || self.result_seg != self.segment
        {
            return None;
        }
        let r = self.result.as_ref()?;
        Some(r.sample_of(self.shown_range(r.symbols.len()).1, self.sample_rate))
    }

    /// Tests: move the playback to symbol `pos`.
    #[cfg(test)]
    pub(crate) fn set_pos(&mut self, pos: f64) {
        self.pos = pos;
    }

    /// The playback position of the run, in symbols (tests).
    #[cfg(test)]
    pub(crate) fn pos(&self) -> f64 {
        self.pos
    }

    /// [`Self::play_position`] in seconds.
    pub fn position_secs(&self) -> Option<f64> {
        self.play_position().map(|s| s as f64 / self.sample_rate)
    }

    // ------------------------------------------------------------- P-42, P-43

    /// Record samples `[start, end)` of the symbols shown on the plane (`None`: nothing in
    /// the record is shown: the corrector's training symbols). Also under Corr-ON (P-42,
    /// P-55): the corrected result's range is the record part it covers.
    pub fn shown_segment(&self) -> Option<(usize, usize)> {
        if self.isd_view() || self.sample_rate <= 0.0 {
            return None;
        }
        let r = self.result.as_ref()?;
        let (s, e) = r.segment_of(self.shown_range(r.symbols.len()), self.sample_rate);
        (e > s).then_some((s, e))
    }

    /// `Mark segment` (P-42): the document's V markers around the symbols shown.
    pub fn mark_segment(&self, actions: &mut Vec<PpAction>) -> bool {
        match self.shown_segment() {
            Some((s, e)) => {
                actions.push(PpAction::SetMarkers(s, e));
                true
            }
            None => false,
        }
    }

    /// `Run segment` (P-43): `Start` again on the document's V markers (a run going is
    /// broken off first; its tracked values are not taken over). The upper graph's window
    /// moves to the segment's start when it lies outside it (the next Auto trains there).
    pub fn run_on_segment(&mut self, actions: &mut Vec<PpAction>) {
        if self.playing || self.computing || self.track_run {
            self.press_break(actions);
            self.stopped_at = None;
        }
        self.segment = self.doc_v.filter(|(a, b)| b > a);
        // The corrector trains on the upper graph's window (P-55): moved to the segment when
        // it is outside, so the next Auto corrects the segment (tester's video: "use Auto for
        // the segment").
        if let Some((a, b)) = self.segment {
            let s = self
                .view_start()
                .unwrap_or(self.sel.time.map_or(0, |t| t.0.min(t.1)));
            if !(a..b).contains(&s) {
                self.set_view_start(Some(a));
            }
        }
        self.press_start();
    }

    /// `Whole`: demodulate the window's selection again.
    pub fn clear_segment(&mut self) {
        if self.segment.take().is_some() {
            self.dirty = true;
        }
    }

    /// The selection the demodulation runs on: the window's, its V range replaced by the
    /// `Run segment` one.
    pub fn demod_sel(&self) -> Selection {
        let mut s = self.sel;
        if let Some(t) = self.segment {
            s.time = Some(t);
        }
        s
    }

    /// `Mark segment` / `Run segment`.
    pub(super) fn segment_buttons(
        &mut self,
        ui: &mut egui::Ui,
        size: Vec2,
        actions: &mut Vec<PpAction>,
    ) {
        let small = |t: &str| {
            egui::Button::new(RichText::new(t).size(12.0))
                .wrap_mode(egui::TextWrapMode::Extend)
                .min_size(size)
        };
        if ui
            .add_enabled(self.shown_segment().is_some(), small("Mark segment"))
            .on_hover_text(
                "Set the V markers of the document around the symbols shown (P-42); Undo \
                 restores the old ones",
            )
            .on_disabled_hover_text(
                "Needs a demodulation (not while the plane shows the corrector's training \
                 symbols)",
            )
            .clicked()
        {
            self.mark_segment(actions);
        }
        // With Corr-ON the corrected signal of the segment is demodulated (P-55).
        let can_run = self.doc_v.is_some_and(|(a, b)| b > a);
        if ui
            .add_enabled(can_run, small("Run segment"))
            .on_hover_text(
                "Start again on the V markers of the document only (P-43; with Corr-ON the \
                 corrected signal of that part); Whole, right of the quality strip, returns \
                 to the selection",
            )
            .on_disabled_hover_text("Needs V markers in the document")
            .clicked()
        {
            self.run_on_segment(actions);
        }
    }

    // ------------------------------------------------------------- P-44

    /// The quality curve the current settings ask for.
    pub fn quality_params(&self) -> QualityParams {
        let mut d = self.params;
        d.passes = 1;
        d.non_stop = false;
        // The curve rates the record without the equalizer (P-46, `pp_quality` docs): its
        // settings do not make the curve stale.
        d.eq = sa_analysis::phaseplane::EqParams::default();
        QualityParams {
            demod: d,
            block_symbols: 0,
        }
    }

    /// The curve shown was computed with other settings, on another selection or of another
    /// signal (Corr-ON / Corr-OFF, other corrector taps).
    pub fn quality_stale(&self) -> bool {
        self.quality.is_some()
            && self.q_req != Some((self.quality_params(), self.sel, self.corr_on()))
    }

    /// The curve shown (or being computed) is of the corrected signal (Corr-ON, P-55).
    pub fn quality_of_corrected(&self) -> bool {
        self.q_req.as_ref().is_some_and(|q| q.2.is_some())
    }

    /// Ask for the quality curve with the current settings (one job at a time).
    pub fn request_quality(&mut self, actions: &mut Vec<PpAction>) {
        if self.q_computing {
            return;
        }
        let p = self.quality_params();
        self.q_req = Some((p, self.sel, self.corr_on()));
        self.q_computing = true;
        self.q_error = None;
        actions.push(PpAction::Quality(p));
    }

    /// A quality curve finished.
    pub fn set_quality(&mut self, c: QualityCurve) {
        self.q_computing = false;
        self.q_error = None;
        self.quality = Some(Arc::new(c));
    }

    /// The quality job failed (`None`: cancelled).
    pub fn quality_failed(&mut self, msg: Option<String>) {
        self.q_computing = false;
        if msg.is_some() {
            self.q_error = msg;
        }
    }

    /// Set the V markers to the blocks `i0..=i1` of the curve.
    pub fn select_blocks(
        &self,
        i0: usize,
        i1: usize,
        actions: &mut Vec<PpAction>,
    ) -> Option<(usize, usize)> {
        let (s, e) = self.quality.as_ref()?.span(i0, i1)?;
        actions.push(PpAction::SetMarkers(s, e));
        Some((s, e))
    }

    /// The samples `[s, e)` of the upper graph's window (P-37: `Blocks` × 512 samples where
    /// the time bar put it, clamped to the live graph's range); `None` unless the upper graph
    /// shows the live graph (not the signal's spectrum, not the ISD corrector).
    pub fn upper_window(&self) -> Option<(usize, usize)> {
        let v = self
            .preview
            .as_ref()
            .filter(|_| self.upper() == super::Upper::Live)?;
        let blocks = self
            .isd
            .params
            .blocks
            .clamp(1, sa_analysis::isd_view::MAX_BLOCKS);
        Some(sa_analysis::isd_view::window_of(
            v.range,
            blocks,
            self.view_start().unwrap_or(v.range.0),
        ))
    }

    /// The frame of the upper graph's window on the quality strip (P-45): the window within
    /// the curve's range; `None` without a curve, without a live graph or when they do not
    /// overlap.
    pub fn quality_frame(&self) -> Option<(usize, usize)> {
        let (a, b) = self.quality.as_ref()?.range;
        let (s, e) = self.upper_window()?;
        (e > a && s < b).then(|| (s.max(a), e.min(b)))
    }

    /// A click on the quality strip at sample `at` (P-45): the upper graph's window is
    /// centred there (clamped to the range) and re-computed as after a time-bar move (which
    /// also brings the live graph back from the ISD corrector's). `false` without a live
    /// graph or while the upper graph shows the signal's spectrum.
    pub fn show_at(&mut self, at: usize) -> bool {
        let Some(range) = self
            .preview
            .as_ref()
            .filter(|_| self.upper() != super::Upper::Signal)
            .map(|v| v.range)
        else {
            return false;
        };
        let blocks = self
            .isd
            .params
            .blocks
            .clamp(1, sa_analysis::isd_view::MAX_BLOCKS);
        let (s, e) = sa_analysis::isd_view::window_of(range, blocks, range.0);
        let start = at.saturating_sub((e - s) / 2);
        let (s, _) = sa_analysis::isd_view::window_of(range, blocks, start);
        self.set_view_start(Some(s));
        true
    }

    /// `Best`: the V markers on the longest good run of the curve.
    pub fn select_best(&self, actions: &mut Vec<PpAction>) -> Option<(usize, usize)> {
        let (a, b) = self.quality.as_ref()?.best_run(BEST_DROP_DB)?;
        self.select_blocks(a, b, actions)
    }

    /// The row under the lower half: `Quality` / `Best`, the strip, `Whole`.
    pub(super) fn quality_row(&mut self, ui: &mut egui::Ui, actions: &mut Vec<PpAction>) {
        ui.horizontal(|ui| {
            let small = Vec2::new(80.0, 18.0);
            ui.vertical(|ui| {
                ui.set_width(84.0);
                ui.spacing_mut().item_spacing.y = 3.0;
                if ui
                    .add_enabled(
                        !self.q_computing,
                        egui::Button::new(RichText::new("Quality").size(12.0)).min_size(small),
                    )
                    .on_hover_text(
                        "Compute the relative S/N (P-20) of every block along the selection with \
                         the current Carrier, BR and modes, in the background (P-44); with \
                         Corr-ON of the corrected signal",
                    )
                    .clicked()
                {
                    self.request_quality(actions);
                }
                if ui
                    .add_enabled(
                        self.quality.is_some(),
                        egui::Button::new(RichText::new("Best").size(12.0)).min_size(small),
                    )
                    .on_hover_text(
                        "Set the V markers to the longest run of blocks within 3 dB of the \
                         typical level of the best part (short dips bridged)",
                    )
                    .clicked()
                {
                    self.select_best(actions);
                }
            });
            let w = (ui.available_width() - 70.0).max(100.0);
            let (rect, resp) =
                ui.allocate_exact_size(Vec2::new(w, QSTRIP_H), Sense::click_and_drag());
            self.q_rect = rect;
            self.quality_strip(ui, rect, &resp, actions);
            if ui
                .add_enabled(
                    self.segment.is_some(),
                    egui::Button::new(RichText::new("Whole").size(12.0))
                        .min_size(Vec2::new(60.0, 18.0)),
                )
                .on_hover_text("Demodulate the whole selection again (after Run segment)")
                .clicked()
            {
                self.clear_segment();
            }
        });
    }

    /// The strip: one bar per block (per pixel column the worst block), the document's V
    /// markers, the `Run segment` range, a drag and the position of the run.
    fn quality_strip(
        &mut self,
        ui: &mut egui::Ui,
        rect: Rect,
        resp: &egui::Response,
        actions: &mut Vec<PpAction>,
    ) {
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, Color32::BLACK);
        let font = egui::FontId::proportional(11.0);
        let Some(c) = self.quality.clone() else {
            let msg = if self.q_computing {
                "computing the quality curve…".to_string()
            } else if let Some(e) = &self.q_error {
                e.clone()
            } else {
                "Quality: the S/N of the demodulation along the selection (press Quality)".into()
            };
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                font,
                Color32::GRAY,
            );
            return;
        };
        let (a, b) = c.range;
        let len = b.saturating_sub(a).max(1) as f64;
        let x_of = |s: usize| {
            rect.left() + (s.saturating_sub(a) as f64 / len).min(1.0) as f32 * rect.width()
        };
        let s_of = |x: f32| {
            let f = f64::from(((x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0));
            (a + (f * len) as usize).min(b.saturating_sub(1))
        };
        let lo = c
            .blocks
            .iter()
            .map(|q| q.db)
            .fold(c.baseline_db - 3.0, f64::min);
        let hi = c.max_db().unwrap_or(lo).max(lo + 6.0) + 1.0;
        let top = rect.top() + 12.0;
        let y_of = |db: f64| {
            rect.bottom() - ((db - lo) / (hi - lo)).clamp(0.0, 1.0) as f32 * (rect.bottom() - top)
        };
        // One bar per pixel column: its worst block.
        let mut k = 0;
        while k < c.blocks.len() {
            let x0 = x_of(c.blocks[k].start);
            let col = x0.floor();
            let (mut j, mut worst) = (k, k);
            while j + 1 < c.blocks.len() && x_of(c.blocks[j + 1].start).floor() <= col {
                j += 1;
                if c.blocks[j].db < c.blocks[worst].db {
                    worst = j;
                }
            }
            let q = &c.blocks[worst];
            let x1 = x_of(c.blocks[j].end).max(x0 + 1.0);
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x0, y_of(q.db)), Pos2::new(x1, rect.bottom())),
                0.0,
                block_color(q, c.baseline_db),
            );
            k = j + 1;
        }
        let span_x = |(s, e): (usize, usize)| (x_of(s.max(a)), x_of(e.min(b)));
        if let Some((s, e)) = self.doc_v.filter(|(s, e)| e > s && *e > a && *s < b) {
            let (x0, x1) = span_x((s, e));
            p.rect_filled(
                Rect::from_x_y_ranges(x0..=x1.max(x0 + 1.0), rect.y_range()),
                0.0,
                Color32::from_white_alpha(28),
            );
            for x in [x0, x1] {
                p.line_segment(
                    [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                    Stroke::new(1.0, GREEN),
                );
            }
        }
        if let Some((s, e)) = self.segment {
            let (x0, x1) = span_x((s, e));
            p.rect_stroke(
                Rect::from_x_y_ranges(x0..=x1.max(x0 + 1.0), rect.y_range()),
                0.0,
                Stroke::new(1.5, CYAN),
                egui::StrokeKind::Inside,
            );
        }
        if let Some((i0, i1)) = self.q_drag
            && let Some(sp) = c.span(i0, i1)
        {
            let (x0, x1) = span_x(sp);
            p.rect_filled(
                Rect::from_x_y_ranges(x0..=x1.max(x0 + 1.0), rect.y_range()),
                0.0,
                Color32::from_white_alpha(60),
            );
        }
        // The upper graph's window (P-45).
        if let Some(fr) = self.quality_frame() {
            let (x0, x1) = span_x(fr);
            p.rect_stroke(
                Rect::from_x_y_ranges(x0..=x1.max(x0 + 2.0), rect.y_range().shrink(1.0)),
                0.0,
                Stroke::new(1.0, WINDOW_FRAME),
                egui::StrokeKind::Inside,
            );
        }
        if let Some(pos) = self.play_position()
            && (a..=b).contains(&pos)
        {
            let x = x_of(pos);
            p.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(2.0, Color32::WHITE),
            );
        }
        let stale = if !self.quality_stale() {
            ""
        } else if self.q_req.as_ref().is_some_and(|q| q.2 != self.corr_on()) {
            "   (the corrector changed: press Quality)"
        } else {
            "   (other settings now: press Quality)"
        };
        // The title on a dark backing: the V markers' cyan frame and the bars must not cover
        // it (tester's video: "241[22] symbols" under the frame).
        let galley = ui.painter().layout_no_wrap(
            format!(
                "S/N per block ({} symbols){}, {lo:.0}…{hi:.0} dB{stale}",
                c.block_symbols,
                if self.quality_of_corrected() {
                    " of the corrected signal"
                } else {
                    ""
                }
            ),
            font,
            if stale.is_empty() {
                Color32::from_gray(170)
            } else {
                Color32::from_rgb(230, 150, 40)
            },
        );
        let at = rect.left_top() + Vec2::new(4.0, 0.0);
        p.rect_filled(
            Rect::from_min_size(
                at - Vec2::new(2.0, 0.0),
                galley.size() + Vec2::new(4.0, 0.0),
            ),
            2.0,
            Color32::from_black_alpha(200),
        );
        p.galley(at, galley, Color32::WHITE);
        // Hover: the block's time and value; drag / double-click: the V markers; click: the
        // upper graph's window (P-45).
        let sr = c.sample_rate.max(1e-9);
        let block_at = |x: f32| c.block_at(s_of(x));
        if let Some(h) = resp.hover_pos()
            && let Some(i) = block_at(h.x)
        {
            let q = &c.blocks[i];
            let state = if q.floor {
                "no constellation"
            } else if q.carrier_locked {
                "carrier locked"
            } else {
                "not locked"
            };
            self.hover = format!(
                "{:.3}–{:.3} s   S/N {:.1} dB   {state}   (click: show here, double-click: \
                 mark block, drag: mark span)",
                q.start as f64 / sr,
                q.end as f64 / sr,
                q.db
            );
            crate::plot_cursor::apply(ui.ctx(), Some(crate::plot_cursor::PlotHit::Select), None);
        }
        if resp.drag_started()
            && let Some(o) = ui.input(|i| i.pointer.press_origin())
            && let Some(i) = block_at(o.x)
        {
            self.q_drag = Some((i, i));
        }
        if resp.dragged()
            && let Some((i0, _)) = self.q_drag
            && let Some(pt) = resp.interact_pointer_pos()
            && let Some(i) = block_at(pt.x)
        {
            self.q_drag = Some((i0, i));
        }
        if resp.drag_stopped()
            && let Some((i0, i1)) = self.q_drag.take()
        {
            self.select_blocks(i0, i1, actions);
        }
        if resp.double_clicked()
            && let Some(pt) = resp.interact_pointer_pos()
            && let Some(i) = block_at(pt.x)
        {
            self.select_blocks(i, i, actions);
        } else if resp.clicked()
            && let Some(pt) = resp.interact_pointer_pos()
        {
            self.show_at(s_of(pt.x));
        }
    }
}
