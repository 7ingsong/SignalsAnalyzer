//! U-22 (GitHub issue #16): the sonogram's lower toolbar scrolls sideways in a narrow window
//! with the program's classic scroll bar placed below the icons (never over them); a window
//! wide enough for the row shows no bar and keeps its layout.

use super::*;
use crate::loader::LoadSource;
use std::time::{Duration, Instant};

const SR: f64 = 8000.0;

struct Run {
    a: SaApp,
    time: f64,
    screen: egui::Vec2,
}

impl Run {
    fn new(screen: egui::Vec2) -> Run {
        Run {
            a: SaApp::with_context(egui::Context::default(), None, Default::default()),
            time: 0.0,
            screen,
        }
    }

    /// One frame; returns the repaint delay the frame asked for.
    fn frame(&mut self) -> Duration {
        self.time += 0.03;
        let ctx = self.a.ctx.clone();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, self.screen)),
            time: Some(self.time),
            ..Default::default()
        };
        let mut f = eframe::Frame::_new_kittest();
        let out = ctx.run_ui(input, |ui| eframe::App::ui(&mut self.a, ui, &mut f));
        let delay = out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);
        out.drop_without_applying_deltas();
        delay
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame();
        }
    }

    fn pump(&mut self, what: &str, done: impl Fn(&SaApp) -> bool) {
        let t0 = Instant::now();
        loop {
            self.a.poll_jobs();
            if done(&self.a) && self.a.jobs.is_empty() {
                return;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(60),
                "{what}: timed out; errors {:?}",
                self.a.errors
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Open a short synthetic WAV and draw a few frames.
    fn open(&mut self, tag: &str) -> (DocId, PathBuf) {
        let d = std::env::temp_dir().join(format!("sa-u22-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let x = sa_gen::tone(SR, 8000, 1500.0, 0.3, 0.0);
        let path = d.join("tone.wav");
        sa_io::write_wav_file_meta(&path, &x, SR, sa_io::WavSampleFormat::Float32, None).unwrap();
        self.a
            .start_load(path.clone(), LoadSource::Wav(ChannelSelection::LEFT));
        self.pump("open", |a| a.graph.len() == 1);
        self.frames(6);
        (*self.a.graph.ids().last().unwrap(), d)
    }

    fn bar(&self, id: DocId) -> (egui::Rect, Option<egui::Rect>) {
        self.a.views[&id].sono.last_lower_bar()
    }
}

/// A narrow window: the toolbar row overflows, the classic bar is drawn under the icons (no
/// overlap with the row or with an icon), as wide as the row.
#[test]
fn narrow_window_bar_below_the_icons() {
    let mut r = Run::new(egui::vec2(700.0, 700.0));
    let (id, d) = r.open("narrow");
    let (row, bar) = r.bar(id);
    let bar = bar.expect("the toolbar overflows a 700-point window");
    assert!(row.is_positive(), "{row:?}");
    assert!(
        bar.top() >= row.bottom(),
        "bar {bar:?} over the row {row:?}"
    );
    assert_eq!(bar.height(), crate::ui_kit::BAR);
    assert!((bar.left() - row.left()).abs() < 0.5, "{bar:?} {row:?}");
    assert!((bar.width() - row.width()).abs() < 0.5, "{bar:?} {row:?}");
    // The row is one icon high, not the whole window.
    assert!(row.height() < 60.0, "{row:?}");
    let dc = r.a.views[&id].sono.last_dc_button();
    if dc.is_positive() && row.intersects(dc) {
        assert!(
            dc.bottom() <= bar.top(),
            "icon {dc:?} under the bar {bar:?}"
        );
    }
    // Stable: the same layout frame after frame.
    for _ in 0..5 {
        r.frames(1);
        assert_eq!(r.bar(id), (row, Some(bar)));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A wide window: the row fits, no bar is drawn and nothing is reserved for it.
#[test]
fn wide_window_has_no_bar() {
    let mut r = Run::new(egui::vec2(2600.0, 900.0));
    let (id, d) = r.open("wide");
    let (row, bar) = r.bar(id);
    assert!(row.is_positive(), "{row:?}");
    assert!(bar.is_none(), "{bar:?} in a wide window");
    for _ in 0..5 {
        r.frames(1);
        assert_eq!(r.bar(id), (row, None));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Frames until the app stops asking for an immediate repaint (the sonogram is computed).
fn settle(r: &mut Run) {
    for _ in 0..400 {
        r.a.poll_jobs();
        if r.frame() > Duration::ZERO {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("the window never settles");
}

/// U-22 review: a resize across the overflow width (the bar appears / goes away) changes the
/// height under the plot; the frame of the change asks for a repaint, and the very next frame
/// already has the final layout (no clipped toolbar or gap until the next input event).
#[test]
fn resize_across_the_overflow_settles_in_one_frame() {
    let mut r = Run::new(egui::vec2(2600.0, 900.0));
    let (id, d) = r.open("resize");
    settle(&mut r);
    assert!(r.bar(id).1.is_none());
    for (w, bar_after) in [(700.0, true), (2600.0, false)] {
        r.screen = egui::vec2(w, 900.0);
        let delay = r.frame();
        assert_eq!(r.bar(id).1.is_some(), bar_after, "width {w}");
        assert_eq!(
            delay,
            Duration::ZERO,
            "width {w}: the change asks for a repaint"
        );
        r.frame();
        let next = r.bar(id);
        let plot = r.a.views[&id].sono.last_plot();
        // The layout of that next frame is the final one.
        settle(&mut r);
        r.frames(3);
        assert_eq!(
            r.bar(id),
            next,
            "width {w}: layout moved after the next frame"
        );
        assert_eq!(r.a.views[&id].sono.last_plot(), plot, "width {w}");
        let (row, bar) = next;
        let bottom = bar.map_or(row.bottom(), |b| b.bottom());
        assert!(
            bottom <= 900.0,
            "width {w}: toolbar {bottom} off the screen"
        );
        assert!(plot.bottom() < row.top(), "width {w}: {plot:?} {row:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
