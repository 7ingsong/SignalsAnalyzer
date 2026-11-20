//! Screenshot mode (`--screenshot out.png`): open the files, wait until loading and the
//! visible sonogram tiles are done (or a timeout), save a PNG of the window and exit.
//! Used for visual verification without looking at the screen.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use sa_core::Selection;

/// Options of the screenshot mode.
#[derive(Debug, Clone)]
pub struct ScreenshotOptions {
    /// Output PNG.
    pub path: PathBuf,
    /// V markers to place, seconds.
    pub select_time: Option<(f64, f64)>,
    /// H markers to place, Hz.
    pub select_freq: Option<(f64, f64)>,
    /// Take the screenshot anyway after this long.
    pub timeout: Duration,
}

/// Frames to wait after everything is ready (GPU upload and one clean paint).
const SETTLE_FRAMES: u32 = 5;
/// Minimum time everything must stay ready (lets egui window fade-in animations finish).
const SETTLE_TIME: Duration = Duration::from_millis(600);

/// State machine of the screenshot mode.
#[derive(Debug)]
pub struct Screenshot {
    opts: ScreenshotOptions,
    expected_docs: usize,
    start: Instant,
    ready_frames: u32,
    ready_since: Option<Instant>,
    requested: bool,
    closing: bool,
    done: Arc<AtomicBool>,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

impl Screenshot {
    /// Screenshot of `expected_docs` documents.
    pub fn new(opts: ScreenshotOptions, expected_docs: usize) -> Self {
        Screenshot {
            opts,
            expected_docs,
            start: Instant::now(),
            ready_frames: 0,
            ready_since: None,
            requested: false,
            closing: false,
            done: Arc::new(AtomicBool::new(false)),
            result: Arc::new(Mutex::new(None)),
        }
    }

    /// Number of documents to wait for.
    pub fn expected_docs(&self) -> usize {
        self.expected_docs
    }

    /// Markers to place on every opened document.
    pub fn initial_selection(&self, sample_rate: f64) -> Selection {
        let mut sel = Selection::default();
        if let Some((a, b)) = self.opts.select_time {
            let s = |t: f64| (t.max(0.0) * sample_rate).round() as usize;
            sel = sel.with_time(s(a), s(b));
        }
        if let Some((lo, hi)) = self.opts.select_freq {
            sel = sel.with_freq(lo, hi);
        }
        sel
    }

    /// Call once per frame.
    pub fn update(&mut self, ctx: &egui::Context, loading: bool, settled: bool, errors: bool) {
        ctx.request_repaint();
        if self.done.load(Ordering::Acquire) {
            if !self.closing {
                self.closing = true;
                match self.result.lock().map(|r| r.clone()) {
                    Ok(Some(Ok(()))) => {
                        eprintln!("Screenshot saved to {}", self.opts.path.display())
                    }
                    Ok(Some(Err(e))) => eprintln!("Screenshot failed: {e}"),
                    _ => eprintln!("Screenshot failed"),
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        }
        if self.requested {
            return;
        }
        let ready = !loading && (settled || errors || self.expected_docs == 0);
        self.ready_frames = if ready { self.ready_frames + 1 } else { 0 };
        if !ready {
            self.ready_since = None;
        } else if self.ready_since.is_none() {
            self.ready_since = Some(Instant::now());
        }
        let settled = self.ready_frames >= SETTLE_FRAMES
            && self.ready_since.is_some_and(|t| t.elapsed() >= SETTLE_TIME);
        let timed_out = self.start.elapsed() > self.opts.timeout;
        if settled || timed_out {
            if timed_out {
                eprintln!("Screenshot: timeout, saving the current state");
            }
            self.requested = true;
            let path = self.opts.path.clone();
            let done = Arc::clone(&self.done);
            let result = Arc::clone(&self.result);
            let ctx2 = ctx.clone();
            ctx.request_screenshot(move |img| {
                let [w, h] = img.size;
                let pixels = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                let rgba = sa_render::RgbaImage {
                    width: w,
                    height: h,
                    pixels,
                };
                let r = rgba.save_png(&path).map_err(|e| e.to_string());
                if let Ok(mut g) = result.lock() {
                    *g = Some(r);
                }
                done.store(true, Ordering::Release);
                ctx2.request_repaint();
            });
        }
    }
}
