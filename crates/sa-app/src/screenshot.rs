//! Screenshot mode (`--screenshot out.png`): open the files, wait until loading and the
//! visible sonogram tiles are done (or a timeout), save a PNG of the window and exit.
//! Used for visual verification without looking at the screen.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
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
/// Process exit code of screenshot mode: 0 saved, [`EXIT_SAVE_FAILED`] the PNG could not be
/// written, [`EXIT_NO_FRAME`] no frame was rendered (watchdog). `main` exits with it.
pub static EXIT_CODE: AtomicI32 = AtomicI32::new(0);
/// Exit code: the PNG could not be written.
pub const EXIT_SAVE_FAILED: i32 = 1;
/// Exit code: the watchdog gave up waiting for a frame.
pub const EXIT_NO_FRAME: i32 = 3;

/// Exit code for a screenshot result (`None`: no result at all).
pub fn exit_code(result: Option<&Result<(), String>>) -> i32 {
    match result {
        Some(Ok(())) => 0,
        _ => EXIT_SAVE_FAILED,
    }
}

/// The watchdog exits the process this long after the timeout if no screenshot was saved
/// (e.g. the OS stopped delivering frames to a hidden window).
const WATCHDOG_GRACE: Duration = Duration::from_secs(15);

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
    /// `--export-window`: also save this content rectangle (points, at the given pixels per
    /// point) of the same screenshot, as File ▸ Export image… does (E-4).
    window: Option<(PathBuf, egui::Rect, f32)>,
}

impl Screenshot {
    /// Screenshot of `expected_docs` documents.
    pub fn new(opts: ScreenshotOptions, expected_docs: usize) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        Screenshot {
            opts,
            expected_docs,
            start: Instant::now(),
            ready_frames: 0,
            ready_since: None,
            requested: false,
            closing: false,
            done,
            result: Arc::new(Mutex::new(None)),
            window: None,
        }
    }

    /// Start the watchdog: repaint requests from a separate thread from the timeout on (the
    /// event loop may idle when the OS throttles a background window), and a hard exit
    /// [`WATCHDOG_GRACE`] after the timeout, so screenshot mode can never hang.
    pub fn start_watchdog(&self, ctx: &egui::Context) {
        let (ctx, done, timeout) = (ctx.clone(), Arc::clone(&self.done), self.opts.timeout);
        let result = Arc::clone(&self.result);
        let start = self.start;
        std::thread::Builder::new()
            .name("screenshot-watchdog".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(250));
                    if done.load(Ordering::Acquire) {
                        // Give the UI a moment to close the window by itself.
                        std::thread::sleep(Duration::from_secs(5));
                        let code = result
                            .lock()
                            .map(|r| exit_code(r.as_ref()))
                            .unwrap_or(EXIT_SAVE_FAILED);
                        std::process::exit(code);
                    }
                    let t = start.elapsed();
                    if t >= timeout {
                        ctx.request_repaint();
                    }
                    if t >= timeout + WATCHDOG_GRACE {
                        eprintln!(
                            "Screenshot failed: no frame was rendered within {:.0} s after the \
                             timeout (window hidden?)",
                            WATCHDOG_GRACE.as_secs_f64()
                        );
                        std::process::exit(EXIT_NO_FRAME);
                    }
                }
            })
            .ok();
    }

    /// Export the window content `rect` to `path` with the screenshot (`--export-window`).
    pub fn set_window_export(&mut self, path: PathBuf, rect: egui::Rect, ppp: f32) {
        self.window = Some((path, rect, ppp));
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
                let r = self.result.lock().map(|r| r.clone()).ok().flatten();
                match &r {
                    Some(Ok(())) => {
                        eprintln!("Screenshot saved to {}", self.opts.path.display())
                    }
                    Some(Err(e)) => eprintln!("Screenshot failed: {e}"),
                    None => eprintln!("Screenshot failed"),
                }
                EXIT_CODE.store(exit_code(r.as_ref()), Ordering::Release);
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
            let window = self.window.clone();
            ctx.request_screenshot(move |img| {
                if let Some((p, rect, ppp)) = &window {
                    match crate::export::save_crop(&img, *rect, *ppp, p) {
                        Ok(()) => eprintln!("Window image saved to {}", p.display()),
                        Err(e) => eprintln!("Window image failed: {e}"),
                    }
                }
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
