//! Export of window images and result tables (E-4).
//!
//! * CSV: a window asks for an export with [`request_csv`] (a table from
//!   `sa_analysis::export`, the same bytes `sa … --format csv` prints); the app takes the
//!   requests at the end of the frame ([`take_csv_requests`]), asks for the file name and
//!   writes it (never over a source file, G-2).
//! * Image: [`ImageExport`] raises the window, waits a few frames (menus and popups close),
//!   takes a screenshot of the main window and saves the window's content area — below its
//!   title bar — as PNG or a one-page PDF ([`save_crop`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, Id, Rect};
use sa_analysis::export::Table;
use sa_render::{ImageFormat, RgbaImage};

/// A CSV export asked for by a window: default file name (without extension) and the text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvRequest {
    pub name: String,
    pub csv: String,
}

fn csv_queue_id() -> Id {
    Id::unique("sa_export_csv_requests")
}

/// Ask the app to save `table` as CSV (file dialog with `name`.csv).
pub fn request_csv(ctx: &egui::Context, name: &str, table: &Table) {
    request_csv_text(ctx, name, table.to_csv());
}

/// [`request_csv`] with the CSV text made already (e.g. by a background job).
pub fn request_csv_text(ctx: &egui::Context, name: &str, csv: String) {
    let req = CsvRequest {
        name: sanitize(name),
        csv,
    };
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<Vec<CsvRequest>>(csv_queue_id())
            .push(req)
    });
}

/// The CSV exports asked for since the last call.
pub fn take_csv_requests(ctx: &egui::Context) -> Vec<CsvRequest> {
    ctx.data_mut(|d| std::mem::take(d.get_temp_mut_or_default::<Vec<CsvRequest>>(csv_queue_id())))
}

/// An "Export CSV…" button; `table` is built only when it is clicked.
pub fn csv_button(ui: &mut egui::Ui, name: &str, table: impl FnOnce() -> Table) -> bool {
    let clicked = ui
        .button("Export CSV...")
        .on_hover_text("Save this table as CSV (header row, '.' decimal point)")
        .clicked();
    if clicked {
        request_csv(ui.ctx(), name, &table());
    }
    clicked
}

/// A file name from a window title: letters, digits and `-_.()` kept, the rest `_`.
pub fn sanitize(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || "-_.()".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "export".into() } else { s }
}

/// Crop `img` (a screenshot of the main window, physical pixels) to `rect` (points) at
/// `ppp` pixels per point.
pub fn crop(img: &egui::ColorImage, rect: Rect, ppp: f32) -> RgbaImage {
    let [w, h] = img.size;
    let full = RgbaImage {
        width: w,
        height: h,
        pixels: img.pixels.iter().flat_map(|c| c.to_array()).collect(),
    };
    let r = Rect::from_min_max(
        (rect.min.to_vec2() * ppp).round().to_pos2(),
        (rect.max.to_vec2() * ppp).round().to_pos2(),
    );
    let x0 = r.min.x.max(0.0) as usize;
    let y0 = r.min.y.max(0.0) as usize;
    let x1 = r.max.x.max(0.0) as usize;
    let y1 = r.max.y.max(0.0) as usize;
    full.crop(x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
}

/// Crop and save as PNG or PDF (by the extension of `path`; the PDF page has the window's
/// size in points).
pub fn save_crop(img: &egui::ColorImage, rect: Rect, ppp: f32, path: &Path) -> Result<(), String> {
    let c = crop(img, rect, ppp);
    if c.width == 0 || c.height == 0 {
        return Err("the window is outside the screen".into());
    }
    c.save_as(path, ImageFormat::from_path(path), 72.0 * f64::from(ppp))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Frames between the request and the screenshot (the menu that asked closes, the window is
/// raised and painted).
const WAIT_FRAMES: u8 = 3;

/// A pending window image export.
#[derive(Debug)]
struct Pending {
    id: Id,
    path: PathBuf,
    frames: u8,
}

/// The image export of one window at a time.
#[derive(Debug, Default)]
pub struct ImageExport {
    pending: Option<Pending>,
    /// Results of the screenshots (written by the encoding thread).
    done: Arc<Mutex<Vec<Result<PathBuf, String>>>>,
    /// Tooltips are hidden while waiting for the screenshot (Help ▸ Show tooltips is
    /// re-applied afterwards, U-36).
    tooltips_hidden: bool,
}

impl ImageExport {
    /// Export the content of window `id` to `path` in a few frames.
    pub fn start(&mut self, id: Id, path: PathBuf) {
        self.pending = Some(Pending {
            id,
            path,
            frames: WAIT_FRAMES,
        });
    }

    /// Call once per frame; `content` gives the content rectangle of a window shown in the
    /// last frame (`None`: the window was closed, the export is dropped).
    pub fn update(&mut self, ctx: &egui::Context, content: impl Fn(Id) -> Option<Rect>) {
        let Some(p) = &mut self.pending else {
            return;
        };
        ctx.request_repaint();
        if p.frames > 0 {
            p.frames -= 1;
            // No tooltips in the image (they need the pointer to rest: an infinite delay).
            if !self.tooltips_hidden {
                self.tooltips_hidden = true;
                ctx.all_styles_mut(|s| s.interaction.tooltip_delay = f32::INFINITY);
            }
            return;
        }
        if std::mem::take(&mut self.tooltips_hidden) {
            // The option's flag is the source of truth (U-36).
            crate::tooltips::set_show_tooltips(ctx, crate::tooltips::show_tooltips(ctx));
        }
        let Some(p) = self.pending.take() else {
            return;
        };
        let Some(rect) = content(p.id) else {
            if let Ok(mut d) = self.done.lock() {
                d.push(Err("the window was closed".into()));
            }
            return;
        };
        let ppp = ctx.pixels_per_point();
        let done = Arc::clone(&self.done);
        let failed = Arc::clone(&self.done);
        let ctx2 = ctx.clone();
        ctx.request_screenshot(move |img| {
            // Cropping and PNG / PDF encoding off the UI thread.
            let spawned = std::thread::Builder::new()
                .name("export-image".into())
                .spawn(move || {
                    let r = save_crop(&img, rect, ppp, &p.path).map(|()| p.path.clone());
                    if let Ok(mut d) = done.lock() {
                        d.push(r);
                    }
                    ctx2.request_repaint();
                });
            if let Err(e) = spawned
                && let Ok(mut d) = failed.lock()
            {
                d.push(Err(format!("could not start the export thread: {e}")));
            }
        });
    }

    /// Finished exports since the last call.
    pub fn take_results(&self) -> Vec<Result<PathBuf, String>> {
        self.done
            .lock()
            .map(|mut d| std::mem::take(&mut *d))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Color32, pos2, vec2};

    #[test]
    fn csv_requests_queue() {
        let ctx = egui::Context::default();
        let mut t = Table::new(&["freq_hz"]);
        t.push(vec!["1800.5".into()]);
        request_csv(&ctx, "Spectrum peaks: x/y", &t);
        let r = take_csv_requests(&ctx);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].name, "Spectrum_peaks__x_y");
        assert_eq!(r[0].csv, "freq_hz\n1800.5\n");
        assert!(take_csv_requests(&ctx).is_empty());
        assert_eq!(sanitize("  "), "export");
    }

    /// A headless window: its content rectangle (from the MDI registry) cropped out of a
    /// synthetic screenshot gives a PNG of the expected size, not blank.
    #[test]
    fn png_of_a_headless_window_has_its_size() {
        let ctx = egui::Context::default();
        let mut mdi = crate::mdi::Mdi::default();
        let id = Id::unique("export-test");
        let mut open = true;
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1000.0, 700.0));
        let area = Rect::from_min_size(pos2(0.0, 20.0), vec2(1000.0, 660.0));
        for _ in 0..4 {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            };
            let out = ctx.run_ui(input, |ui| {
                mdi.begin_frame();
                mdi.show(
                    ui.ctx(),
                    id,
                    egui::RichText::new("Spectrum"),
                    &mut open,
                    Rect::from_min_size(pos2(100.0, 80.0), vec2(400.0, 300.0)),
                    [200.0, 150.0],
                    area,
                    false,
                    |ui| {
                        let s = ui.available_size();
                        ui.allocate_exact_size(s, egui::Sense::hover());
                    },
                );
            });
            out.drop_without_applying_deltas();
        }
        mdi.begin_frame();
        let w = mdi
            .windows()
            .iter()
            .find(|w| w.id == id)
            .expect("registered");
        assert_eq!(w.title, "Spectrum");
        let c = w.content;
        // Content: below the title bar, inside the window.
        assert!(c.width() > 350.0 && c.height() > 240.0, "{c:?}");
        assert!(c.top() > 80.0 + 10.0 && c.left() >= 100.0, "{c:?}");
        // A 2× (Retina) screenshot: black, the window content white with a red diagonal.
        let ppp = 2.0;
        let (sw, sh) = (2000, 1400);
        let mut img = egui::ColorImage::filled([sw, sh], Color32::BLACK);
        for y in 0..sh {
            for x in 0..sw {
                let p = pos2(x as f32 / ppp, y as f32 / ppp);
                if c.contains(p) {
                    img.pixels[y * sw + x] = if x == y { Color32::RED } else { Color32::WHITE };
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("sa_export_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("w.png");
        save_crop(&img, c, ppp, &png).unwrap();
        let bytes = std::fs::read(&png).unwrap();
        assert!(bytes.len() > 100);
        let dec = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut r = dec.read_info().unwrap();
        let mut px = vec![0; r.output_buffer_size().unwrap()];
        let info = r.next_frame(&mut px).unwrap();
        assert_eq!(
            (info.width, info.height),
            (
                (c.width() * ppp).round() as u32,
                (c.height() * ppp).round() as u32
            )
        );
        // Only the window content: no black screen pixels at the corners.
        assert_eq!(&px[..4], &[255, 255, 255, 255]);
        assert!(px.as_chunks::<4>().0.iter().any(|p| p == &[255, 0, 0, 255]));
        let pdf = dir.join("w.pdf");
        save_crop(&img, c, ppp, &pdf).unwrap();
        assert!(std::fs::read(&pdf).unwrap().starts_with(b"%PDF"));
        assert!(
            save_crop(
                &img,
                Rect::from_min_size(pos2(5000.0, 0.0), vec2(5.0, 5.0)),
                ppp,
                &png
            )
            .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
