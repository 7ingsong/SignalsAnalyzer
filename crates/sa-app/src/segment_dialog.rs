//! Open a segment of a large file (U-7): Start and Duration in seconds (with an `hh:mm:ss.mmm`
//! read-out), Start / Previous / Next / End stepping by one duration, and a bar of the whole
//! file with the segment highlighted (click or drag moves it). Files with more than
//! [`sa_io::LARGE_FILE_BYTES`] of data open through it (the default segment is sized by the
//! decoded memory, [`sa_io::DECODED_BUDGET_BYTES`]); smaller ones with Segment… of the
//! Open file explorer.
//!
//! [`SegmentPick`] is the dialog's pure logic (tested without a UI); [`SegmentDialog`] draws
//! it.

use std::path::PathBuf;

use eframe::egui::{self, Color32, RichText, Sense, Vec2};
use sa_io::segment::hms;
use sa_io::{DECODED_BUDGET_BYTES, Extent, LARGE_FILE_BYTES, Segment};

use crate::loader::{LoadOptions, LoadSource};

/// The segment being picked in a file of `extent`; always inside the file and at least one
/// frame long (for a non-empty file).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentPick {
    pub extent: Extent,
    pub seg: Segment,
}

impl SegmentPick {
    /// The default: the first segment of the largest duration that decodes into at most
    /// [`DECODED_BUDGET_BYTES`] of memory (the whole file if it fits).
    pub fn new(extent: Extent) -> SegmentPick {
        SegmentPick {
            extent,
            seg: extent.default_segment(DECODED_BUDGET_BYTES),
        }
    }

    fn frames(&self) -> u64 {
        self.extent.frames
    }

    /// Clamp: length 1…frames, start 0…frames − length.
    fn fix(&mut self) {
        let n = self.frames();
        self.seg.len = self.seg.len.clamp(n.min(1), n);
        self.seg.start = self.seg.start.min(n - self.seg.len);
    }

    /// Start in seconds (rounded to a frame, clamped so the segment stays in the file).
    pub fn set_start_secs(&mut self, s: f64) {
        self.seg.start = Segment::from_secs(s, 0.0, self.extent.sample_rate).start;
        self.fix();
    }

    /// Duration in seconds (rounded to a frame, at least one, at most the file); the start
    /// moves back if the segment would run past the end.
    pub fn set_duration_secs(&mut self, d: f64) {
        self.seg.len = Segment::from_secs(0.0, d, self.extent.sample_rate).len;
        self.fix();
    }

    /// Start button: the first segment.
    pub fn first(&mut self) {
        self.seg.start = 0;
    }

    /// Previous: one duration back (not before the start of the file).
    pub fn prev(&mut self) {
        self.seg.start = self.seg.start.saturating_sub(self.seg.len);
    }

    /// Next: one duration on (the last segment ends at the end of the file).
    pub fn next(&mut self) {
        self.seg.start = self.seg.start.saturating_add(self.seg.len);
        self.fix();
    }

    /// End button: the last segment (ends at the end of the file).
    pub fn last(&mut self) {
        self.seg.start = self.frames() - self.seg.len;
    }

    /// `true` at the start of the file (Start / Previous do nothing).
    pub fn at_start(&self) -> bool {
        self.seg.start == 0
    }

    /// `true` at the end of the file (Next / End do nothing).
    pub fn at_end(&self) -> bool {
        self.seg.end() >= self.frames()
    }

    /// Centre the segment at the fraction `f` (0…1) of the file (a click or drag on the bar).
    pub fn centre_at(&mut self, f: f64) {
        let c = (f.clamp(0.0, 1.0) * self.frames() as f64).round() as u64;
        self.seg.start = c.saturating_sub(self.seg.len / 2);
        self.fix();
    }

    /// Segment's place in the file as fractions `(start, end)`, for the bar.
    pub fn fractions(&self) -> (f64, f64) {
        let n = self.frames().max(1) as f64;
        (self.seg.start as f64 / n, self.seg.end() as f64 / n)
    }

    /// Bytes of the file's data the segment covers.
    pub fn bytes(&self) -> u64 {
        self.seg.len.saturating_mul(self.extent.frame_bytes)
    }

    /// Bytes of memory the segment decodes into (the selected channel: 4 per real frame, 8
    /// per I/Q frame).
    pub fn mem_bytes(&self) -> u64 {
        self.seg.len.saturating_mul(self.extent.decoded_frame_bytes)
    }

    /// `true` if the segment decodes into more than [`DECODED_BUDGET_BYTES`] (allowed, with a
    /// warning).
    pub fn over_limit(&self) -> bool {
        self.mem_bytes() > DECODED_BUDGET_BYTES
    }
}

/// What the dialog's user decided.
#[derive(Debug, Clone, PartialEq)]
pub enum SegmentOutcome {
    /// Open this segment of the file.
    Open {
        path: PathBuf,
        source: LoadSource,
        segment: Segment,
        /// The other options of the open.
        opts: LoadOptions,
    },
    Cancel,
}

/// The segment dialog of one file.
#[derive(Debug, Clone)]
pub struct SegmentDialog {
    pub path: PathBuf,
    pub source: LoadSource,
    pub pick: SegmentPick,
    /// The other options of the open, passed on to the load.
    pub opts: LoadOptions,
}

/// `1.5 GB`, `300 MB`, `12 kB`.
fn size_text(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.1} kB", b / 1e3)
    } else {
        format!("{b} bytes")
    }
}

impl SegmentDialog {
    pub fn new(
        path: PathBuf,
        source: LoadSource,
        extent: Extent,
        opts: LoadOptions,
    ) -> SegmentDialog {
        SegmentDialog {
            path,
            source,
            pick: SegmentPick::new(extent),
            opts,
        }
    }

    /// Draw the dialog (modal); `Some` when Open or Cancel is chosen.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<SegmentOutcome> {
        let mut out = None;
        let ext = self.pick.extent;
        let sr = ext.sample_rate;
        egui::Modal::new(egui::Id::unique("segment_dialog")).show(ctx, |ui| {
            ui.set_width(520.0);
            ui.heading("Open a segment");
            let name = self
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            ui.label(RichText::new(name).strong());
            ui.label(format!(
                "{} of data, {} ({} samples at {} Hz)",
                size_text(ext.data_bytes()),
                hms(ext.duration_secs()),
                ext.frames,
                sr
            ));
            if ext.is_large() {
                ui.label(
                    RichText::new(format!(
                        "The file is larger than {}: only a segment is read.",
                        size_text(LARGE_FILE_BYTES)
                    ))
                    .weak(),
                );
            }
            ui.add_space(6.0);
            let total = ext.duration_secs();
            let step = (1.0 / sr).max(1e-6);
            egui::Grid::new("segment_grid")
                .num_columns(3)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Start, s");
                    let mut start = self.pick.seg.start_secs(sr);
                    if ui
                        .add(
                            egui::DragValue::new(&mut start)
                                .range(0.0..=total)
                                .speed((total / 1000.0).max(step))
                                .max_decimals(6),
                        )
                        .changed()
                    {
                        self.pick.set_start_secs(start);
                    }
                    ui.monospace(hms(self.pick.seg.start_secs(sr)));
                    ui.end_row();
                    ui.label("Duration, s");
                    let mut dur = self.pick.seg.duration_secs(sr);
                    if ui
                        .add(
                            egui::DragValue::new(&mut dur)
                                .range(step..=total)
                                .speed((total / 1000.0).max(step))
                                .max_decimals(6),
                        )
                        .changed()
                    {
                        self.pick.set_duration_secs(dur);
                    }
                    ui.monospace(hms(self.pick.seg.duration_secs(sr)));
                    ui.end_row();
                    ui.label("End");
                    ui.label("");
                    ui.monospace(hms(self.pick.seg.end() as f64 / sr));
                    ui.end_row();
                });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let (s, e) = (self.pick.at_start(), self.pick.at_end());
                if ui
                    .add_enabled(!s, egui::Button::new("Start"))
                    .on_hover_text("The first segment")
                    .clicked()
                {
                    self.pick.first();
                }
                if ui
                    .add_enabled(!s, egui::Button::new("Previous"))
                    .on_hover_text("One duration back")
                    .clicked()
                {
                    self.pick.prev();
                }
                if ui
                    .add_enabled(!e, egui::Button::new("Next"))
                    .on_hover_text("One duration on")
                    .clicked()
                {
                    self.pick.next();
                }
                if ui
                    .add_enabled(!e, egui::Button::new("End"))
                    .on_hover_text("The last segment")
                    .clicked()
                {
                    self.pick.last();
                }
            });
            ui.add_space(4.0);
            self.bar(ui);
            ui.horizontal(|ui| {
                ui.small("00:00:00.000");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.small(hms(total));
                });
            });
            let size = format!(
                "Segment: file {}, in memory {}",
                size_text(self.pick.bytes()),
                size_text(self.pick.mem_bytes())
            );
            if self.pick.over_limit() {
                ui.label(
                    RichText::new(format!(
                        "{size} — more than {} in memory; it may be slow",
                        size_text(DECODED_BUDGET_BYTES)
                    ))
                    .color(Color32::from_rgb(220, 150, 0)),
                );
            } else {
                ui.label(size);
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(self.pick.seg.len > 0, egui::Button::new("Open"))
                    .clicked()
                {
                    out = Some(SegmentOutcome::Open {
                        path: self.path.clone(),
                        source: self.source,
                        segment: self.pick.seg,
                        opts: self.opts,
                    });
                }
                if ui.button("Cancel").clicked() {
                    out = Some(SegmentOutcome::Cancel);
                }
            });
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                out = Some(SegmentOutcome::Cancel);
            }
        });
        out
    }

    /// The whole file with the segment highlighted; click or drag centres the segment at the
    /// pointer.
    fn bar(&mut self, ui: &mut egui::Ui) {
        let (rect, resp) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), 26.0),
            Sense::click_and_drag(),
        );
        let v = ui.visuals();
        let p = ui.painter();
        p.rect_filled(rect, 3.0, v.extreme_bg_color);
        p.rect_stroke(
            rect,
            3.0,
            v.widgets.noninteractive.bg_stroke,
            egui::StrokeKind::Inside,
        );
        let (a, b) = self.pick.fractions();
        let x0 = rect.left() + rect.width() * a as f32;
        let x1 = (rect.left() + rect.width() * b as f32).max(x0 + 2.0);
        let seg = egui::Rect::from_min_max(
            egui::pos2(x0, rect.top() + 2.0),
            egui::pos2(x1.min(rect.right()), rect.bottom() - 2.0),
        );
        p.rect_filled(seg, 2.0, v.selection.bg_fill);
        p.rect_stroke(seg, 2.0, v.selection.stroke, egui::StrokeKind::Inside);
        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let f = f64::from((pos.x - rect.left()) / rect.width().max(1.0));
            self.pick.centre_at(f);
        }
        resp.on_hover_text("Click or drag to move the segment");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An extent with `frame_bytes` in the file; decoded as I/Q (8 bytes) when the frame has
    /// at least 2 bytes per value pair, else real (4 bytes).
    fn ext(frames: u64, frame_bytes: u64, sr: f64) -> Extent {
        Extent {
            frames,
            frame_bytes,
            decoded_frame_bytes: if frame_bytes >= 4 { 8 } else { 4 },
            sample_rate: sr,
        }
    }

    /// The default is the first, longest segment under the decoded budget; whole for a small
    /// file.
    #[test]
    fn default_segment() {
        // 1 GB of cs16 at 2 MS/s (250 M frames): 600 MB / 8 = 75 M frames = 37.5 s → 37 s.
        let p = SegmentPick::new(ext(250_000_000, 4, 2e6));
        assert_eq!(p.seg, Segment::new(0, 74_000_000));
        assert!(!p.over_limit() && p.at_start() && !p.at_end());
        assert_eq!((p.bytes(), p.mem_bytes()), (296_000_000, 592_000_000));
        // The same recording as cu8 (2 bytes per frame in the file, I/Q in memory): the same
        // segment and memory, half the file bytes.
        let cu8 = SegmentPick::new(Extent {
            frame_bytes: 2,
            ..p.extent
        });
        assert_eq!(cu8.seg, p.seg);
        assert_eq!((cu8.bytes(), cu8.mem_bytes()), (148_000_000, 592_000_000));
        let small = SegmentPick::new(ext(8000, 2, 8000.0));
        assert_eq!(small.seg, Segment::new(0, 8000));
        assert!(small.at_start() && small.at_end());
    }

    /// Previous / Next step by one duration; the last segment ends at the end of the file
    /// (Next and End clamp), Previous and Start stop at 0.
    #[test]
    fn stepping_and_clamping() {
        let mut p = SegmentPick::new(ext(1000, 1, 10.0));
        p.set_duration_secs(30.0);
        assert_eq!(p.seg, Segment::new(0, 300));
        p.prev();
        assert_eq!(p.seg.start, 0);
        p.next();
        assert_eq!(p.seg.start, 300);
        p.next();
        assert_eq!(p.seg.start, 600);
        p.next();
        assert_eq!(p.seg, Segment::new(700, 300), "Next clamps to the end");
        assert!(p.at_end());
        p.next();
        assert_eq!(p.seg.start, 700);
        p.prev();
        assert_eq!(p.seg.start, 400);
        p.first();
        assert_eq!(p.seg.start, 0);
        p.last();
        assert_eq!(p.seg, Segment::new(700, 300));
        p.prev();
        p.prev();
        p.prev();
        assert_eq!(p.seg.start, 0);
    }

    /// Typed values are rounded to frames and clamped into the file.
    #[test]
    fn fields_clamp() {
        let mut p = SegmentPick::new(ext(1000, 1, 10.0));
        p.set_duration_secs(20.0);
        p.set_start_secs(95.0);
        assert_eq!(p.seg, Segment::new(800, 200), "start pulled back");
        p.set_duration_secs(500.0);
        assert_eq!(p.seg, Segment::new(0, 1000), "at most the file");
        p.set_duration_secs(0.0);
        assert_eq!(p.seg.len, 1, "at least one frame");
        p.set_duration_secs(f64::NAN);
        assert_eq!(p.seg.len, 1);
        p.set_start_secs(-5.0);
        assert_eq!(p.seg.start, 0);
        p.set_duration_secs(10.0);
        p.set_start_secs(12.34);
        assert_eq!(p.seg, Segment::new(123, 100));
    }

    /// A click on the bar centres the segment there (clamped at both ends).
    #[test]
    fn bar_moves_the_segment() {
        let mut p = SegmentPick::new(ext(1000, 1, 10.0));
        p.set_duration_secs(10.0);
        p.centre_at(0.5);
        assert_eq!(p.seg, Segment::new(450, 100));
        assert_eq!(p.fractions(), (0.45, 0.55));
        p.centre_at(0.0);
        assert_eq!(p.seg.start, 0);
        p.centre_at(1.0);
        assert_eq!(p.seg.start, 900);
        p.centre_at(7.0);
        assert_eq!(p.seg.start, 900);
    }

    /// A segment over the decoded budget is allowed but flagged.
    #[test]
    fn over_limit_is_flagged() {
        let mut p = SegmentPick::new(ext(1_000_000_000, 8, 1e6));
        assert!(!p.over_limit());
        assert_eq!(p.seg.len, 75_000_000);
        p.set_duration_secs(100.0);
        assert!(p.over_limit());
        assert_eq!((p.bytes(), p.mem_bytes()), (800_000_000, 800_000_000));
    }
}
